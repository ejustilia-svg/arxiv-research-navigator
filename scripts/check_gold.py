"""Проверяет разметку эталона: структуру записей и то, что каждая цитата дословно есть в указанном фрагменте.

    python scripts/check_gold.py                          # data/gold/*.jsonl
    python scripts/check_gold.py data/gold/gold_example.jsonl

Нужен data/processed/chunks.jsonl (появляется после `python scripts/collect.py fulltext`).
Код возврата 1, если есть ошибки: так удобно отсеивать черновики, сгенерированные LLM.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data/processed/chunks.jsonl"
GOLD_DIR = ROOT / "data/gold"

FIELDS = ("method", "datasets", "metrics")
QUESTION_TYPES = {"extractive", "numeric", "unanswerable"}
STATUSES = {"draft", "checked"}
DRAFT_SOURCES = {"llm", "human"}  # кто подготовил первую версию записи
_DASHES = str.maketrans({ch: "-" for ch in "‐‑‒–—―−"})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    # та же нормализация, что в backend/app/graph/nodes/verify_citations.py
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", text.casefold()).strip()


def load_chunks(ids: set[str]) -> dict[tuple[str, str], str]:
    if not CHUNKS.exists():
        sys.exit(f"Нет {CHUNKS.relative_to(ROOT)}. Сначала: python scripts/collect.py fulltext")
    texts: dict[tuple[str, str], str] = {}
    with CHUNKS.open(encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            if chunk["arxiv_id"] in ids:
                key = (chunk["arxiv_id"], chunk["anchor"])
                # якорь может повторяться (длинный абзац разбит на части) — склеиваем
                texts[key] = texts.get(key, "") + " " + chunk["text"]
    return texts


def check_evidence(where: str, evidence: list, arxiv_id: str, texts: dict) -> list[str]:
    errors = []
    if not evidence:
        errors.append(f"{where}: нет evidence")
    for item in evidence:
        anchor, quote = item.get("anchor", ""), item.get("quote", "")
        source = texts.get((arxiv_id, anchor))
        if source is None:
            errors.append(f"{where}: якоря {anchor!r} нет в chunks.jsonl")
        elif not quote or normalize(quote) not in normalize(source):
            errors.append(f"{where}: цитата не найдена дословно в {anchor}: {quote[:70]!r}")
    return errors


def check_record(rec: dict, texts: dict) -> list[str]:
    arxiv_id = rec.get("arxiv_id", "?")
    errors = []
    if rec.get("status") not in STATUSES:
        errors.append(f"status должен быть одним из {sorted(STATUSES)}")
    if rec.get("status") == "checked" and not rec.get("checked_by"):
        errors.append("status=checked, но checked_by пуст")
    if rec.get("draft_source") not in DRAFT_SOURCES:
        errors.append(f"draft_source должен быть одним из {sorted(DRAFT_SOURCES)}")
    fields = rec.get("fields", {})
    for name in FIELDS:
        field = fields.get(name)
        if field is None:
            errors.append(f"нет поля {name}")
            continue
        value = field.get("value")
        if value == "N/A":  # значения в статье нет — якорь не нужен
            continue
        if not value:
            errors.append(f"{name}.value пустой: если значения нет, пишем \"N/A\"")
        if name != "method" and not isinstance(value, list):
            errors.append(f"{name}.value должен быть списком")
        for key in field.get("aliases", {}):
            if isinstance(value, list) and key not in value:
                errors.append(f"{name}.aliases: ключа {key!r} нет в value")
        errors += check_evidence(name, field.get("evidence", []), arxiv_id, texts)
    for q in rec.get("questions", []):
        qid = q.get("id", "?")
        if q.get("type") not in QUESTION_TYPES:
            errors.append(f"{qid}: type должен быть одним из {sorted(QUESTION_TYPES)}")
        if not q.get("question") or not q.get("answer"):
            errors.append(f"{qid}: пустой question или answer")
        if q.get("type") != "unanswerable" or q.get("evidence"):
            errors += check_evidence(qid, q.get("evidence", []), arxiv_id, texts)
    return [f"{arxiv_id}: {e}" for e in errors]


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted(GOLD_DIR.glob("*.jsonl"))
    records = [json.loads(line) for p in paths for line in p.open(encoding="utf-8") if line.strip()]
    texts = load_chunks({r["arxiv_id"] for r in records})
    errors = [e for rec in records for e in check_record(rec, texts)]
    ids = [r["arxiv_id"] for r in records]
    errors += [f"{a}: статья размечена больше одного раза" for a in sorted({a for a in ids if ids.count(a) > 1})]
    qids = [q.get("id") for r in records for q in r.get("questions", [])]
    errors += [f"{q}: повторяющийся id вопроса" for q in sorted({q for q in qids if qids.count(q) > 1})]
    for e in errors:
        print("ОШИБКА", e)
    checked = sum(r.get("status") == "checked" for r in records)
    from_llm = sum(r.get("draft_source") == "llm" for r in records)
    questions = sum(len(r.get("questions", [])) for r in records)
    print(f"Статей: {len(records)} (черновик от LLM: {from_llm}, проверено человеком: {checked}), вопросов: {questions}, ошибок: {len(errors)}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
