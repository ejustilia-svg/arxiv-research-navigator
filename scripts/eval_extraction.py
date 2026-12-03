"""Считает точность, полноту и F1 для датасетов и метрик, которые пайплайн извлекает из статей.

Берёт статьи из data/gold/gold.jsonl, заполняет таблицу кодом бэкенда без изменений
(backend/app/graph/nodes/extract.py) и сравнивает результат с разметкой.
Сам скрипт только выбирает фрагменты статьи и считает совпадения.

    python scripts/eval_extraction.py                    # оба режима, все статьи
    python scripts/eval_extraction.py --mode product     # как в продукте: 5 фрагментов статьи
    python scripts/eval_extraction.py --mode wide --k 15 # тот же промпт, но 15 фрагментов
    python scripts/eval_extraction.py --limit 2          # быстрая проверка на 2 статьях

У тарифа NeuralDeep лимит 10 запросов в минуту, поэтому запросы идут по одному с паузой.

Нужны .env с NEURALDEEP_* и data/processed/chunks.jsonl. Результаты — в data/eval_results/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.graph.nodes import extract, verify_citations  # noqa: E402
from backend.app.schemas import TableRow  # noqa: E402
from backend.app.services.search import tokenize  # noqa: E402
from backend.app.utils.llm import get_chat_model, llm_is_configured  # noqa: E402

GOLD = ROOT / "data/gold/gold.jsonl"
CHUNKS = ROOT / "data/processed/chunks.jsonl"
OUT = ROOT / "data/eval_results"
FIELDS = ("datasets", "metrics")
QUESTION = "What method does the paper propose, on which datasets or benchmarks is it evaluated, and with which evaluation metrics?"
SELECT_QUERY = "dataset datasets benchmark benchmarks evaluate evaluation metric metrics experiments results accuracy F1 table"


def load_chunks(ids: set[str]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {i: [] for i in ids}
    with CHUNKS.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["arxiv_id"] in by:
                by[c["arxiv_id"]].append(c)
    return by


def select_chunks(chunks: list[dict], k: int) -> list[dict]:
    """Топ-k фрагментов статьи по BM25 под запрос про датасеты и метрики (аннотация — всегда первой)."""
    abstract = [c for c in chunks if c["type"] == "abstract"][:1]
    rest = [c for c in chunks if c["type"] != "abstract" and c.get("text")]
    if not rest:
        return abstract
    bm25 = BM25Okapi([tokenize(c["text"]) for c in rest])
    scores = bm25.get_scores(tokenize(SELECT_QUERY))
    top = sorted(range(len(rest)), key=lambda i: scores[i], reverse=True)[: max(0, k - len(abstract))]
    return abstract + [rest[i] for i in sorted(top)]  # порядок как в статье


def as_paper(rec: dict) -> dict:
    return {"arxiv_id": rec["arxiv_id"], "title": rec["title"]}


def run_product(rec: dict, chunks: list[dict]) -> tuple[dict | None, list[dict], str]:
    """Ровно как в пайплайне: extract.run берёт до 5 фрагментов статьи."""
    state = {"user_query": QUESTION, "retrieved_papers": [as_paper(rec)], "retrieved_chunks": chunks, "unverified_flags": []}
    state = extract.run(state)
    rows = state.get("table", [])
    return (rows[0] if rows else None), chunks, "; ".join(state.get("unverified_flags", []))


def run_wide(rec: dict, chunks: list[dict]) -> tuple[dict | None, list[dict], str]:
    """Тот же промпт и схема из extract.py, но все выбранные фрагменты, а не первые 5."""
    context = "\n\n".join(
        f"[{i}] {str(c.get('text', ''))[:3000]}\nURL: {c.get('url', '')}" for i, c in enumerate(chunks, start=1)
    )
    row = (extract._PROMPT | get_chat_model().with_structured_output(TableRow)).invoke({"question": QUESTION, "context": context})
    return {**row.model_dump(), "arxiv_id": rec["arxiv_id"], "title": rec["title"]}, chunks, ""


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold().replace("$\\infty$", "infinite").replace("∞", "infinite")
    return re.sub(r"[^0-9a-zа-яё+@*]", "", s)


def pred_forms(p: str) -> set[str]:
    """«Intersection over Union (IoU)» сравниваем целиком, без скобок и по содержимому скобок."""
    forms = {norm(p), norm(re.sub(r"\([^)]*\)", "", p))}
    forms.update(norm(x) for x in re.findall(r"\(([^)]*)\)", p))
    return {f for f in forms if f}


def match(pred: list[str], gold_field: dict, lenient: bool) -> tuple[int, int, int, list, list]:
    gold = gold_field.get("value")
    if gold == "N/A" or not gold:
        return 0, len(pred), 0, list(pred), []
    names = {g: {norm(g), *(norm(a) for a in gold_field.get("aliases", {}).get(g, []))} for g in gold}
    used, fp_items = set(), []
    for p in pred:
        pf = pred_forms(p)
        hit = None
        for g, forms in names.items():  # сначала ещё не найденные, затем уже найденные — тогда это повтор, а не FP
            if pf & forms or (lenient and any(len(f) >= 3 and len(n) >= 3 and (f in n or n in f) for f in forms for n in pf)):
                hit = g
                if g not in used:
                    break
        if hit:
            used.add(hit)
        else:
            fp_items.append(p)
    fn_items = [g for g in gold if g not in used]
    return len(used), len(fp_items), len(fn_items), fp_items, fn_items


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"P": round(p, 3), "R": round(r, 3), "F1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "TP": tp, "FP": fp, "FN": fn}


def verified_share(row: dict, chunks: list[dict]) -> dict:
    """Доля непустых полей datasets/metrics, которые verify_citations подтвердил дословно."""
    state = {"retrieved_chunks": chunks, "claims": [], "table": [dict(row)], "citations": [], "unverified_flags": []}
    checks = verify_citations.run(state)["table"][0]["field_verification"]
    return {f: checks.get(f) for f in FIELDS if row.get(f)}


def evaluate(mode: str, records: list[dict], by: dict, k: int, workers: int, pause: float) -> dict:
    runner = run_product if mode == "product" else run_wide

    def one(rec):
        chunks = select_chunks(by[rec["arxiv_id"]], 5 if mode == "product" else k)
        t = time.time()
        for attempt in range(4):  # тариф NeuralDeep: 3 запроса одновременно, 10 в минуту
            try:
                row, used, flags = runner(rec, chunks)
                # extract.run сам перехватывает ошибки API и пишет их во флаги — считаем это сбоем вызова
                err = flags if "Не удалось извлечь" in flags else ""
            except Exception as e:  # noqa: BLE001
                row, used, flags, err = None, chunks, "", repr(e)[:300]
            if not err or attempt == 3:
                break
            time.sleep(30 if "429" in err else 10)
        time.sleep(pause)
        print(f"  {mode} {rec['arxiv_id']} {'ОШИБКА' if err else 'ok'} {round(time.time() - t, 1)}s", flush=True)
        return rec, (None if err else row), used, flags, err, round(time.time() - t, 1)

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, records))
    failed = [r[0]["arxiv_id"] for r in results if r[4]]
    results = [r for r in results if not r[4]]  # упавшие вызовы не считаем «ничего не нашла»

    totals = {f"{f}_{m}": [0, 0, 0] for f in FIELDS for m in ("strict", "lenient")}
    ver = {f: [0, 0] for f in FIELDS}
    papers = []
    for rec, row, used, flags, err, sec in results:
        entry = {"arxiv_id": rec["arxiv_id"], "status": rec["status"], "sec": sec, "error": err, "flags": flags,
                 "chunks": [c["anchor"] for c in used]}
        for f in FIELDS:
            pred = list((row or {}).get(f) or [])
            entry[f"{f}_pred"] = pred
            for m in ("strict", "lenient"):
                tp, fp, fn, fpi, fni = match(pred, rec["fields"][f], m == "lenient")
                for i, v in enumerate((tp, fp, fn)):
                    totals[f"{f}_{m}"][i] += v
                if m == "lenient":
                    entry[f"{f}_FP"], entry[f"{f}_FN"] = fpi, fni
        if row:
            for f, ok in verified_share(row, used).items():
                ver[f][0] += bool(ok)
                ver[f][1] += 1
        papers.append(entry)
    summary = {key: prf(*v) for key, v in totals.items()}
    summary["verified_fields"] = {f: f"{a}/{b}" for f, (a, b) in ver.items()}
    summary["errors"] = len(failed)
    summary["failed_papers"] = failed
    summary["gold_checked"] = sum(r["status"] == "checked" for r in records)
    return {"mode": mode, "k": 5 if mode == "product" else k, "n": len(papers), "summary": summary, "papers": papers}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["product", "wide", "both"], default="both")
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pause", type=float, default=6.5, help="пауза после вызова, сек (лимит 10 запросов в минуту)")
    args = ap.parse_args()
    if not llm_is_configured():
        sys.exit("Нет NEURALDEEP_* в .env")
    records = [json.loads(l) for l in GOLD.open(encoding="utf-8") if l.strip()]
    if args.limit:
        records = records[: args.limit]
    by = load_chunks({r["arxiv_id"] for r in records})
    OUT.mkdir(parents=True, exist_ok=True)
    modes = ["product", "wide"] if args.mode == "both" else [args.mode]
    for mode in modes:
        res = evaluate(mode, records, by, args.k, args.workers, args.pause)
        path = OUT / f"extraction_{mode}.json"
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        s = res["summary"]
        print(f"\n[{mode}] статей в подсчёте {res['n']}, фрагментов {res['k']}, эталон проверен людьми: {s['gold_checked']}, не удалось вызвать: {s['errors']} {s['failed_papers']}")
        for f in FIELDS:
            for m in ("strict", "lenient"):
                x = s[f"{f}_{m}"]
                print(f"  {f:8} {m:7} P={x['P']:.3f} R={x['R']:.3f} F1={x['F1']:.3f}  (TP {x['TP']}, FP {x['FP']}, FN {x['FN']})")
        print(f"  подтверждено проверкой цитат: {s['verified_fields']}  -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
