"""Интеграционная проверка /query без платных вызовов. См. docs/rag_metrics.md."""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from eval_rag import ROOT, evaluate, lines, normalize

sys.path.insert(0, str(ROOT))


def check_quotes(gold, corpus):
    """Проверяем действующий верификатор на цитате, неверном источнике и подмене цифры."""
    from backend.app.graph.nodes.verify_citations import run

    parts = defaultdict(list)
    for c in corpus.values():
        parts[c["arxiv_id"], c["anchor"]].append(c)
    counts = Counter()
    for p in gold:
        paper = p["arxiv_id"]
        for q in p["questions"]:
            for e in q["evidence"]:
                quote = e["quote"]
                candidates = parts[paper, e["anchor"]]
                correct = next(
                    (c for c in candidates if normalize(quote) in normalize(c["text"])), None
                )
                if not correct:
                    raise ValueError(f"{q['id']}: проверьте разметку и версию корпуса")
                wrong = next(
                    c
                    for c in corpus.values()
                    if c["arxiv_id"] == paper
                    and c["anchor"] != e["anchor"]
                    and normalize(quote) not in normalize(c["text"])
                )
                cases = [("original", quote, 1), ("wrong_source", quote, 2)]
                changed = re.sub(r"[0-9]", lambda m: str((int(m[0]) + 1) % 10), quote, count=1)
                if changed != quote and normalize(changed) not in normalize(correct["text"]):
                    cases.append(("changed_digit", changed, 1))
                for label, text, index in cases:
                    claim = {
                        "claim_text": q["answer"],
                        "evidence_quote": text,
                        "citation_indices": [index],
                    }
                    state = run(
                        {
                            "claims": [claim],
                            "retrieved_chunks": [correct, wrong],
                            "citations": [{"index": index}],
                        }
                    )
                    checked = state["claims"][0]
                    counts[label] += 1
                    counts[label + "_citation_verified"] += int(state["citations"][0]["verified"])
                    counts[label + "_exact"] += int(checked["verified"])
                    counts[label + "_near"] += int(bool(checked.get("near_verified")))
    return counts


def request(client, qid, question):
    result = client.post("/query", json={"question": question, "mode": "test"})
    result.raise_for_status()
    response = result.json()
    if not response["degraded"] or response["claims"]:
        raise RuntimeError("Ожидался резервный режим без генерации")
    return {"id": qid, "response": response}


def compare(gold, ru, en, corpus):
    by_paper = {q["id"]: p["arxiv_id"] for p in gold for q in p["questions"]}
    delta = defaultdict(list)
    results, examples = {}, {}
    for lang, records in (("ru", ru), ("en", en)):
        summary = evaluate(gold, records, 8, corpus)
        details = summary.pop("details")
        for d in details:
            qid = d["id"]
            r = d["retrieval"]
            if r:
                examples.setdefault(qid, {})[lang] = {
                    "paper": r["paper_hit"],
                    "first": round(1 / r["rr"]) if r["rr"] else None,
                    "recall": r["recall"],
                    "quote_recall": r["quote_recall"],
                }
        summary["by_k"] = {k: evaluate(gold, records, k, corpus)["retrieval"] for k in (1, 3, 5)}
        results[lang] = summary
    for qid, pair in examples.items():
        delta[by_paper[qid]].append(pair["en"]["recall"] - pair["ru"]["recall"])
    # Парный бутстреп: вопросы одной статьи остаются вместе.
    rng = random.Random(42)
    groups = list(delta.values())
    samples = []
    for _ in range(10000):
        sample = rng.choices(groups, k=len(groups))
        samples.append(sum(map(sum, sample)) / sum(map(len, sample)))
    samples.sort()
    results["recall_delta_ci95"] = [round(samples[i], 4) for i in (250, 9749)]
    results["per_question"] = examples
    return results


def benchmark(root):
    from fastapi.testclient import TestClient

    from backend.app.main import app
    from backend.app.utils.llm import llm_is_configured

    if llm_is_configured():
        raise RuntimeError("Для демо нужно отключить LLM")
    paths = [
        root / "chunks.jsonl",
        root / "papers.parquet",
        ROOT / "data/gold/gold.jsonl",
        ROOT / "data/gold/demo_queries_en.json",
    ]
    chunks = list(lines(paths[0]))
    corpus = {c["chunk_id"]: c for c in chunks}
    if len(corpus) != len(chunks):
        raise ValueError("Повтор chunk_id")
    ids = {c["arxiv_id"] for c in chunks}
    gold = list(lines(paths[2]))
    present = [p for p in gold if p["arxiv_id"] in ids]
    queries = json.loads(paths[3].read_text(encoding="utf-8"))
    if set(queries) != {q["id"] for p in present for q in p["questions"]}:
        raise ValueError("Демо-корпус и список запросов не согласованы")
    ru, en, absent = [], [], []
    with TestClient(app) as client:
        for p in gold:
            for q in p["questions"]:
                record = request(client, q["id"], q["question"])
                if p["arxiv_id"] in ids:
                    ru.append(record)
                    en.append(request(client, q["id"], queries[q["id"]]))
                else:
                    absent.append(record)
    return dict(
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        papers=len(ids),
        chunks=len(corpus),
        gold_papers=len(present),
        absent_queries=len(absent),
        absent_with_sources=sum(bool(r["response"]["citations"]) for r in absent),
        verifier=check_quotes(present, corpus),
        **compare(present, ru, en, corpus),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=ROOT / "data/demo/processed")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        dest = Path(temp) / "processed"
        dest.mkdir()
        for name in ("chunks.jsonl", "papers.parquet"):
            shutil.copyfile(args.demo / name, dest / name)
        # Не используем локальный FAISS и платный ключ даже при заполненном .env.
        os.environ.update(
            ARXIV_DATA_DIR=temp, NEURALDEEP_API_KEY="", RAG_TOP_K="8", RAG_MAX_PAPERS="20"
        )
        print(json.dumps(benchmark(dest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
