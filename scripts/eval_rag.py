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
    scores = {
        key: round(mean(row[key] for row in rows), 4)
        for key in rows[0]
        if all(key in row for row in rows)
    }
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
                found = set(p["chunks"][: run["k"]])
                recalls.append(len(found & targets) / len(targets))
                if remaining := targets - {"abstract"}:
                    body.append(len(found & remaining) / len(remaining))
            # Счётчики сохранены во время исходного вызова модели.
            cells = [
                tuple(map(int, x.split("/"))) for x in run["summary"]["verified_fields"].values()
            ]
            results.append(
                {
                    "verified_cells": sum(v for v, _ in cells),
                    "nonempty_cells": sum(n for _, n in cells),
                    "method": method,
                    "k": run["k"],
                    "papers": len(recalls),
                    "recall": round(mean(recalls), 4),
                    "body_n": len(body),
                    "body_recall": round(mean(body), 4),
                }
            )
    return results


def anchor(c):
    prefix = (c.get("arxiv_id") or "") + "#"
    chunk = c.get("chunk_id") or ""
    if not chunk.startswith(prefix):
        return ""
    return re.sub(r"~\d+$", "", chunk[len(prefix) :])


def valid_link(c, papers):
    paper = c.get("arxiv_id")
    if not paper or paper not in papers:
        return False
    part = anchor(c)
    if not part:
        return False
    target = (
        f"https://arxiv.org/abs/{paper}"
        if part == "abstract"
        else f"https://arxiv.org/html/{paper}#{part}"
    )
    if pdf := re.fullmatch(r"p([1-9]\d*)\.b\d+", part):
        target = f"https://arxiv.org/pdf/{paper}#page={pdf[1]}"
    return c.get("url") == target


def score(response, paper, question, k, corpus=None):
    """Проверяем ссылки независимо от флага verified, при наличии корпуса сверяем текст."""

    papers = [p["arxiv_id"] for p in response.get("papers", [])]
    citations = response.get("citations", [])
    frequencies = Counter(c.get("index") for c in citations)
    by_index = {
        i: c for i, c in enumerate(citations, 1) if c.get("index") == i and frequencies[i] == 1
    }
    valid = set()
    for i, c in by_index.items():
        if not valid_link(c, papers):
            continue
        if corpus is not None:
            original = corpus.get(c["chunk_id"])
            if not original or any(
                original[key] != c.get(key) for key in ("arxiv_id", "url", "text")
            ):
                continue
        valid.add(i)
    claims = response.get("claims", [])
    counts = Counter(
        queries=1,
        claims=len(claims),
        with_claims=int(bool(claims)),
        links=len(citations),
        valid_links=len(valid),
        with_sources=int(bool(citations)),
        degraded=int(bool(response.get("degraded"))),
    )
    cited = set()
    targets = {(paper, e["anchor"]) for e in question["evidence"]}
    for claim in claims:
        quote = normalize(claim.get("evidence_quote") or "")
        refs = set(claim["citation_indices"])
        cited.update(refs)
        matches = sum(
            bool(quote) and i in by_index and quote in normalize(by_index[i].get("text") or "")
            for i in refs
        )
        if question["type"] != "unanswerable":
            correct = sum(
                i in valid and (by_index[i]["arxiv_id"], anchor(by_index[i])) in targets
                for i in refs
            )
            counts.update(labeled_refs=len(refs), gold_refs=correct)
        counts.update(
            refs=len(refs),
            matches=matches,
            supported=int(bool(refs) and matches == len(refs)),
            grounded=int(bool(refs) and matches == len(refs) and refs <= valid),
        )
    count_cells(response, valid, by_index, counts)
    for ref in re.findall(r"\[(\d+)\]", response.get("answer", "")):
        counts.update(
            inline=1,
            resolved=int(int(ref) in valid),
            linked_to_claim=int(int(ref) in valid & cited),
        )
    if question["type"] == "unanswerable":
        return counts, None
    return counts, retrieval(paper, question, papers, citations, targets, k)


def count_cells(response, valid, by_index, counts):
    for row in response.get("table", []):
        for field in ("task", "method", "datasets", "metrics", "result"):
            values = row.get(field)
            if not values:
                continue
            values = values if isinstance(values, list) else [values]
            indices = row.get("field_citation_indices", {}).get(
                field, row.get("citation_indices", [])
            )
            texts = [
                normalize(by_index[i].get("text") or "")
                for i in indices
                if i in valid and by_index[i]["arxiv_id"] == row.get("arxiv_id")
            ]
            exact = all(normalize(v) and any(normalize(v) in t for t in texts) for v in values)
            counts.update(cells=1, exact_cells=int(exact))


def retrieval(paper, question, papers, citations, targets, k):
    ranked = [(c.get("arxiv_id"), anchor(c)) for c in citations]
    scores = ranking(ranked, targets, k)
    # Отдельно проверяем, что модель увидела эталонную фразу, а не другую часть абзаца.
    quotes = {(e["anchor"], normalize(e["quote"])) for e in question["evidence"] if e.get("quote")}
    if quotes:
        scores["quote_recall"] = sum(
            any(
                (paper, part) == key and quote in normalize((c.get("text") or "")[:2500])
                for key, c in zip(ranked[:k], citations[:k])
            )
            for part, quote in quotes
        ) / len(quotes)
    scores["paper_hit"] = int(paper in papers[:k])
    return scores


def evaluate(gold, records, k, corpus=None):
    questions = {q["id"]: (p["arxiv_id"], q) for p in gold for q in p["questions"]}
    seen, totals, rows, details = set(), Counter(), [], []
    if len(questions) != sum(len(p["questions"]) for p in gold):
        raise ValueError("Повтор id в gold")
    for record in records:
        qid = record["id"]
        if qid in seen or qid not in questions:
            raise ValueError(f"Повторный или неизвестный id: {qid}")
        if "question" in record and record["question"] != questions[qid][1]["question"]:
            raise ValueError(f"{qid}: изменился текст вопроса")
        seen.add(qid)
        if "error" in record:
            totals["errors"] += 1
            response = {}
        else:
            response = record["response"]
        counts, metrics = score(response, *questions[qid], k, corpus)
        totals.update(counts)
        if metrics is not None:
            rows.append(metrics)
        details.append(
            {"id": qid, "counts": counts, "retrieval": metrics, "error": record.get("error")}
        )
    if not seen:
        raise ValueError("Нет ответов для оценки")

    def ratio(a, b):
        return round(totals[a] / totals[b], 4) if totals[b] else None

    return {
        "k": k,
        "corpus_checked": corpus is not None,
        "missing": len(questions) - len(seen),
        "counts": totals,
        "retrieval_n": len(rows),
        "retrieval": aggregate(rows) if rows else None,
        "gold_reference_share": ratio("gold_refs", "labeled_refs"),
        "citation_precision": ratio("matches", "refs"),
        "claim_support": ratio("supported", "claims"),
        "grounded_claim_share": ratio("grounded", "claims"),
        "table_cell_support": ratio("exact_cells", "cells"),
        "source_coverage": ratio("with_sources", "queries"),
        "inline_claim_share": ratio("linked_to_claim", "inline"),
        "claim_coverage": ratio("with_claims", "queries"),
        "link_accuracy": ratio("valid_links", "links"),
        "inline_accuracy": ratio("resolved", "inline"),
        "details": details,
    }


def collect(gold, endpoint, output, limit):
    questions = [q for p in gold for q in p["questions"]]
    with output.open("x", encoding="utf-8") as file:
        for q in questions[:limit]:
            payload = json.dumps({"question": q["question"], "mode": "test"}).encode()
            request = Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
            record = {"id": q["id"], "question": q["question"]}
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
    parser.add_argument(
        "--chunks", type=Path, help="Сверить ссылки с корпусом и ограничить gold его статьями"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()
    if args.k < 1 or (args.limit is not None and (not args.collect or args.limit < 1)):
        parser.error("k и limit должны быть положительными, limit доступен только с --collect")
    gold = list(lines(ROOT / "data/gold/gold.jsonl"))
    corpus = None
    if args.chunks:
        if args.historical:
            parser.error("--historical использует все 30 статей")
        corpus = {}
        for c in lines(args.chunks):
            if c["chunk_id"] in corpus:
                parser.error(f"Повтор chunk_id: {c['chunk_id']}")
            corpus[c["chunk_id"]] = c
        ids = {c["arxiv_id"] for c in corpus.values()}
        gold = [p for p in gold if p["arxiv_id"] in ids]
        if not gold:
            parser.error("В корпусе нет размеченных статей")
    if args.historical:
        report = historical(gold)
    else:
        if args.collect:
            collect(gold, args.endpoint, args.collect, args.limit)
        report = evaluate(gold, lines(args.collect or args.responses), args.k, corpus)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
