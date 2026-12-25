"""Оценка выдачи, цитат и ссылок. Сценарии запуска в docs/rag_metrics.md."""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from urllib.error import URLError
from urllib.request import Request, urlopen

from check_gold import ROOT, normalize


def lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def ranking(items, expected, k):
    """Бинарная релевантность. Повтор занимает место, но не даёт второй балл."""
    positions = {}
    for i, item in enumerate(items[:k], 1):
        if item in expected:
            positions.setdefault(item, i)

    def discount(i):
        return 1 / math.log2(i + 1)

    ideal = sum(map(discount, range(1, min(k, len(expected)) + 1)))
    return {
        "recall": len(positions) / len(expected),
        "hit": int(bool(positions)),
        "rr": 1 / min(positions.values()) if positions else 0,
        "ndcg": sum(map(discount, positions.values())) / ideal,
    }


def aggregate(rows):
    scores = {key: round(mean(row[key] for row in rows), 4) for key in rows[0]}
    scores["mrr"] = scores.pop("rr")
    return scores


def historical(gold):
    expected = {
        p["arxiv_id"]: {e["anchor"] for f in p["fields"].values() for e in f.get("evidence", [])}
        for p in gold
    }
    results = []
    for method in ("bm25", "dense", "hybrid"):
        for mode in ("product", "wide"):
            path = ROOT / f"data/eval_results/extraction_{mode}_fair_{method}_run1.json"
            run = json.loads(path.read_text(encoding="utf-8"))
            papers = run["papers"]
            if Counter(p["arxiv_id"] for p in papers) != Counter(expected.keys()):
                raise ValueError(f"{path}: состав статей не совпадает с gold")
            recalls, body = [], []
            for p in papers:
                targets = expected[p["arxiv_id"]]
                found = set(p["chunks"][:run["k"]])
                recalls.append(len(found & targets) / len(targets))
                if remaining := targets - {"abstract"}:
                    body.append(len(found & remaining) / len(remaining))
            results.append(dict(method=method, k=run["k"], papers=len(recalls),
                                recall=round(mean(recalls), 4), body_n=len(body),
                                body_recall=round(mean(body), 4)))
    return results


def anchor(c):
    prefix = c["arxiv_id"] + "#"
    chunk = c.get("chunk_id") or ""
    if not chunk.startswith(prefix):
        return ""
    return re.sub(r"~\d+$", "", chunk[len(prefix):])


def valid_link(c, papers):
    paper = c.get("arxiv_id")
    if not paper or paper not in papers:
        return False
    part = anchor(c)
    if not part:
        return False
    target = (f"https://arxiv.org/abs/{paper}" if part == "abstract"
              else f"https://arxiv.org/html/{paper}#{part}")
    if pdf := re.fullmatch(r"p([1-9]\d*)\.b\d+", part):
        target = f"https://arxiv.org/pdf/{paper}#page={pdf[1]}"
    return c.get("url") == target


def score(response, paper, question, k):
    papers = [p["arxiv_id"] for p in response.get("papers", [])]
    citations = response.get("citations", [])
    by_index = {i: c for i, c in enumerate(citations, 1) if c.get("index") == i}
    claims = response.get("claims", [])
    counts = Counter(queries=1, claims=len(claims), with_claims=int(bool(claims)),
                     links=len(citations), valid_links=sum(valid_link(c, papers) for c in citations),
                     degraded=int(bool(response.get("degraded"))))
    for claim in claims:
        quote = normalize(claim.get("evidence_quote") or "")
        refs = set(claim["citation_indices"])
        matches = sum(bool(quote) and quote in normalize(by_index.get(i, {}).get("text") or "")
                      for i in refs)
        counts.update(refs=len(refs), matches=matches,
                      supported=int(bool(refs) and matches == len(refs)))
    for ref in re.findall(r"\[(\d+)\]", response.get("answer", "")):
        counts.update(inline=1, resolved=int(int(ref) in by_index))
    if question["type"] == "unanswerable":
        return counts, None
    targets = {(paper, e["anchor"]) for e in question["evidence"]}
    ranked = [(c["arxiv_id"], anchor(c)) for c in citations]
    scores = ranking(ranked, targets, k)
    scores["paper_hit"] = int(paper in papers[:k])
    return counts, scores


def evaluate(gold, records, k):
    questions = {q["id"]: (p["arxiv_id"], q) for p in gold for q in p["questions"]}
    seen, totals, rows, details = set(), Counter(), [], []
    for record in records:
        qid = record["id"]
        if qid in seen or qid not in questions:
            raise ValueError(f"Повторный или неизвестный id: {qid}")
        seen.add(qid)
        if "error" in record:
            totals["errors"] += 1
            response = {}
        else:
            response = record["response"]
        counts, metrics = score(response, *questions[qid], k)
        totals.update(counts)
        if metrics is not None:
            rows.append(metrics)
        details.append(dict(id=qid, counts=counts, retrieval=metrics, error=record.get("error")))
    if not seen:
        raise ValueError("Нет ответов для оценки")

    def ratio(a, b):
        return round(totals[a] / totals[b], 4) if totals[b] else None

    return dict(k=k, missing=len(questions)-len(seen), counts=totals, retrieval_n=len(rows),
                retrieval=aggregate(rows) if rows else None,
                citation_precision=ratio("matches", "refs"),
                claim_support=ratio("supported", "claims"),
                claim_coverage=ratio("with_claims", "queries"),
                link_accuracy=ratio("valid_links", "links"),
                inline_accuracy=ratio("resolved", "inline"), details=details)


def collect(gold, endpoint, output, limit):
    questions = [q for p in gold for q in p["questions"]]
    with output.open("x", encoding="utf-8") as file:
        for q in questions[:limit]:
            payload = json.dumps(dict(question=q["question"], mode="test")).encode()
            request = Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
            record = {"id": q["id"]}
            try:
                with urlopen(request, timeout=150) as result:
                    record["response"] = json.load(result)
            except (URLError, TimeoutError, ValueError, OSError) as exc:
                record["error"] = str(exc)
            print(json.dumps(record, ensure_ascii=False), file=file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--historical", action="store_true")
    source.add_argument("--responses", type=Path)
    source.add_argument("--collect", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/query")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()
    if args.k < 1 or (args.limit is not None and (not args.collect or args.limit < 1)):
        parser.error("k и limit должны быть положительными, limit доступен только с --collect")
    gold = list(lines(ROOT / "data/gold/gold.jsonl"))
    if args.historical:
        report = historical(gold)
    else:
        if args.collect:
            collect(gold, args.endpoint, args.collect, args.limit)
        report = evaluate(gold, lines(args.collect or args.responses), args.k)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
