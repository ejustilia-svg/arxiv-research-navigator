"""Повторный поиск и проверка фиксированных ответов пилота. Ключ LLM не нужен."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from eval_rag import ROOT, evaluate, lines
from eval_rag_demo import request

sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "data/eval_results"


def replay(client, row, query):
    from backend.app.graph.nodes import verify_citations
    from backend.app.schemas import AnswerOutput

    response = request(client, row["id"], query)["response"]
    citations = response["citations"]
    if [c["chunk_id"] for c in citations] != row["chunk_ids"]:
        raise ValueError(f"{row['id']}: выдача отличается от сохранённой")
    output = AnswerOutput.model_validate(row["output"])
    # Используем реальные ссылки /query. Генерацию не повторяем.
    state = verify_citations.run(
        {
            **output.model_dump(),
            "retrieved_chunks": citations,
            "papers": response["papers"],
            "citations": citations,
        }
    )
    return {"id": row["id"], "question": row["question"], "response": state}


def report(folder):
    from fastapi.testclient import TestClient

    from backend.app.main import app
    from backend.app.utils.llm import llm_is_configured

    if llm_is_configured():
        raise RuntimeError("Отключите LLM для повторной проверки")
    inputs = [
        folder / "chunks.jsonl",
        folder / "papers.parquet",
        ROOT / "data/gold/gold.jsonl",
        ROOT / "data/gold/demo_queries_en.json",
    ]
    manifest = json.loads((RESULTS / "rag_demo.json").read_text(encoding="utf-8"))
    for source in inputs:
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["sha256"][source.name]:
            raise ValueError(f"Другая версия {source.name}. См. docs/rag_metrics.md")
    corpus = {c["chunk_id"]: c for c in lines(inputs[0])}
    ids = {c["arxiv_id"] for c in corpus.values()}
    gold = [p for p in lines(inputs[2]) if p["arxiv_id"] in ids]
    queries = json.loads(inputs[3].read_text(encoding="utf-8"))
    pilot = RESULTS / "rag_pilot.jsonl"
    with TestClient(app) as client:
        records = [replay(client, row, queries[row["id"]]) for row in lines(pilot)]
    result = evaluate(gold, records, 8, corpus)
    if result["missing"]:
        raise ValueError("Неполный набор ответов")
    # Режим генерации в этом опыте отдельный. К нему неприменим статус всего графа.
    result["counts"].pop("degraded", None)
    result["generation"] = "ChatGPT Work Mode, offline answers, BM25 English keywords"
    source = {q["id"]: p["arxiv_id"] for p in gold for q in p["questions"]}
    refs = [
        (
            r["id"],
            r["response"]["citations"][i - 1]["arxiv_id"]
            if 1 <= i <= len(r["response"]["citations"])
            else None,
        )
        for r in records
        for claim in r["response"]["claims"]
        for i in set(claim["citation_indices"])
    ]
    result["refs_to_target_paper"] = sum(source[qid] == paper for qid, paper in refs)
    result["answers_citing_other_papers"] = sorted(
        {qid for qid, paper in refs if source[qid] != paper}
    )
    result["pilot_sha256"] = hashlib.sha256(pilot.read_bytes()).hexdigest()
    result["backend_verified"] = sum(
        c["verified"] for r in records for c in r["response"]["claims"]
    )
    rows = result.pop("details")
    review = json.loads((RESULTS / "rag_pilot_review.json").read_text(encoding="utf-8"))
    if set(review) != set(queries):
        raise ValueError("Состав вопросов в разборе не совпадает с пилотом")
    for group, subset in {
        "answerable": [d for d in rows if d["retrieval"]],
        "unanswerable": [d for d in rows if not d["retrieval"]],
        "hit": [d for d in rows if d["retrieval"] and d["retrieval"]["hit"]],
        "miss": [d for d in rows if d["retrieval"] and not d["retrieval"]["hit"]],
    }.items():
        result[group] = {
            "questions": len(subset),
            "answered": sum(d["counts"]["with_claims"] for d in subset),
            "with_gold_ref": sum(d["counts"]["gold_refs"] > 0 for d in subset),
            "review": Counter(review[d["id"]]["grade"] for d in subset),
        }
    result["nonmatching_quotes"] = [
        d["id"] for d in rows if d["counts"]["matches"] < d["counts"]["refs"]
    ]
    result["answers_without_gold_ref"] = [
        d["id"]
        for d in rows
        if d["retrieval"] and d["counts"]["with_claims"] and not d["counts"]["gold_refs"]
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=ROOT / "data/demo/processed")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        dest = Path(temp) / "processed"
        dest.mkdir()
        for name in ("chunks.jsonl", "papers.parquet"):
            shutil.copyfile(args.demo / name, dest / name)
        os.environ.update(
            ARXIV_DATA_DIR=temp, NEURALDEEP_API_KEY="", RAG_TOP_K="8", RAG_MAX_PAPERS="20"
        )
        print(json.dumps(report(dest), indent=2, ensure_ascii=False))
