"""Считает точность, полноту и F1 для датасетов и метрик, которые пайплайн извлекает из статей.

Берёт статьи из data/gold/gold.jsonl, заполняет таблицу кодом бэкенда без изменений
(backend/app/graph/nodes/extract.py) и сравнивает результат с разметкой.
Сам скрипт только выбирает фрагменты статьи и считает совпадения.

    python scripts/eval_extraction.py                    # оба режима, все статьи
    python scripts/eval_extraction.py --mode product     # как в продукте: 5 фрагментов статьи
    python scripts/eval_extraction.py --mode wide --k 15 # тот же промпт, но 15 фрагментов
    python scripts/eval_extraction.py --limit 2          # быстрая проверка на 2 статьях
    python scripts/eval_extraction.py --rescore          # пересчитать сохранённые ответы по исправленной разметке, без LLM
    python scripts/eval_extraction.py --stats --label "dev v3"  # интервалы, macro-F1, парное сравнение; stats_<версия>.json и manifest_<версия>.json
    python scripts/eval_extraction.py --tag run2         # повторный прогон в отдельные файлы, прежние не затираются

У тарифа NeuralDeep лимит 10 запросов в минуту, поэтому запросы идут по одному с паузой.

Нужны .env с NEURALDEEP_* и data/processed/chunks.jsonl. Результаты — в data/eval_results/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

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


def select_chunks_bm25(chunks: list[dict], k: int) -> list[dict]:
    """Топ-k фрагментов статьи по BM25 (аннотация — всегда первой)."""
    abstract = [c for c in chunks if c["type"] == "abstract"][:1]
    rest = [c for c in chunks if c["type"] != "abstract" and c.get("text")]
    if not rest:
        return abstract
    bm25 = BM25Okapi([tokenize(c["text"]) for c in rest])
    scores = bm25.get_scores(tokenize(SELECT_QUERY))
    top = sorted(range(len(rest)), key=lambda i: scores[i], reverse=True)[
        : max(0, k - len(abstract))
    ]
    return abstract + [rest[i] for i in sorted(top)]  # порядок как в статье


def load_hybrid_resources() -> tuple[list[dict], list[dict], Any, Any]:
    """Загружает корпус и существующий FAISS dense-индекс для гибридного отбора."""
    import faiss
    import numpy as np
    from fastembed import TextEmbedding

    from backend.app.config import settings
    from backend.app.services.vector_index import indexable_chunks, load_faiss_index

    corpus = [
        json.loads(line) for line in CHUNKS.open(encoding="utf-8") if line.strip()
    ]
    indexed = indexable_chunks(corpus)
    index = load_faiss_index(
        indexed,
        settings.chunk_index_path,
        settings.chunk_index_manifest_path,
        settings.embedding_model,
    )
    embed_model = TextEmbedding(
        model_name=settings.embedding_model,
        threads=settings.embedding_threads,
    )
    return corpus, indexed, index, embed_model


def select_chunks_hybrid(
    chunks: list[dict],
    k: int,
    indexed_corpus: list[dict],
    faiss_index: Any,
    embed_model: Any,
) -> list[dict]:
    """BM25 + dense-поиск по embeddings внутри одной статьи, объединённые через RRF."""
    import faiss
    import numpy as np

    abstract = [c for c in chunks if c["type"] == "abstract"][:1]
    rest = [c for c in chunks if c["type"] != "abstract" and c.get("text")]
    if not rest:
        return abstract

    limit = max(0, k - len(abstract))
    if limit == 0:
        return abstract

    bm25 = BM25Okapi([tokenize(c["text"]) for c in rest])
    bm25_scores = bm25.get_scores(tokenize(SELECT_QUERY))
    pool_size = max(200, limit)
    bm25_ranked = sorted(range(len(rest)), key=lambda i: bm25_scores[i], reverse=True)[
        :pool_size
    ]

    article_id = str(chunks[0].get("arxiv_id", ""))
    by_chunk_id = {str(c.get("chunk_id") or ""): i for i, c in enumerate(rest)}

    query_embeddings = list(embed_model.query_embed(SELECT_QUERY))
    if len(query_embeddings) != 1:
        raise ValueError("Query embedding must contain exactly one vector.")
    query_vector = np.asarray(query_embeddings, dtype=np.float32).reshape(1, -1)
    if query_vector.shape[1] != faiss_index.d:
        raise ValueError("Query embedding dimension does not match FAISS index.")
    faiss.normalize_L2(query_vector)
    _, dense_indices = faiss_index.search(query_vector, len(indexed_corpus))

    dense_ranked = []
    for global_index in dense_indices[0]:
        if global_index < 0:
            continue
        chunk = indexed_corpus[int(global_index)]
        if str(chunk.get("arxiv_id", "")) != article_id:
            continue
        chunk_id = str(chunk.get("chunk_id") or "")
        if chunk_id in by_chunk_id:
            dense_ranked.append(by_chunk_id[chunk_id])
        if len(dense_ranked) >= pool_size:
            break

    fused: dict[int, float] = {}
    rrf_constant = 60
    for ranked_indices in (bm25_ranked, dense_ranked):
        for rank, index in enumerate(ranked_indices, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (rrf_constant + rank)

    top = sorted(fused, key=lambda i: (-fused[i], i))[:limit]
    return abstract + [rest[i] for i in sorted(top)]


def select_chunks_dense(
    chunks: list[dict],
    k: int,
    indexed_corpus: list[dict],
    faiss_index: Any,
    embed_model: Any,
) -> list[dict]:
    """Dense-поиск только по embedding similarity внутри одной статьи."""
    import faiss
    import numpy as np

    abstract = [c for c in chunks if c["type"] == "abstract"][:1]
    rest = [c for c in chunks if c["type"] != "abstract" and c.get("text")]
    if not rest:
        return abstract

    limit = max(0, k - len(abstract))
    if limit == 0:
        return abstract

    article_id = str(chunks[0].get("arxiv_id", ""))
    by_chunk_id = {str(c.get("chunk_id") or ""): i for i, c in enumerate(rest)}

    query_embeddings = list(embed_model.query_embed(SELECT_QUERY))
    if len(query_embeddings) != 1:
        raise ValueError("Query embedding must contain exactly one vector.")
    query_vector = np.asarray(query_embeddings, dtype=np.float32).reshape(1, -1)
    if query_vector.shape[1] != faiss_index.d:
        raise ValueError("Query embedding dimension does not match FAISS index.")
    faiss.normalize_L2(query_vector)
    _, dense_indices = faiss_index.search(query_vector, len(indexed_corpus))

    dense_ranked = []
    for global_index in dense_indices[0]:
        if global_index < 0:
            continue
        chunk = indexed_corpus[int(global_index)]
        if str(chunk.get("arxiv_id", "")) != article_id:
            continue
        chunk_id = str(chunk.get("chunk_id") or "")
        if chunk_id in by_chunk_id:
            dense_ranked.append(by_chunk_id[chunk_id])
        if len(dense_ranked) >= limit:
            break

    return abstract + [rest[i] for i in sorted(dense_ranked)]


def select_chunks(
    chunks: list[dict],
    k: int,
    retrieval: str = "bm25",
    hybrid_resources: Any = None,
) -> list[dict]:
    if retrieval == "bm25":
        return select_chunks_bm25(chunks, k)
    if hybrid_resources is None:
        raise ValueError(
            "Dense and hybrid resources are required for retrieval=dense or hybrid."
        )
    _, indexed, index, embed_model = hybrid_resources
    if retrieval == "dense":
        return select_chunks_dense(chunks, k, indexed, index, embed_model)
    return select_chunks_hybrid(chunks, k, indexed, index, embed_model)


def as_paper(rec: dict) -> dict:
    return {"arxiv_id": rec["arxiv_id"], "title": rec["title"]}


def run_product(rec: dict, chunks: list[dict]) -> tuple[dict | None, list[dict], str]:
    """Ровно как в пайплайне: extract.run берёт до 5 фрагментов статьи."""
    state: Any = {
        "user_query": QUESTION,
        "retrieved_papers": [as_paper(rec)],
        "retrieved_chunks": chunks,
        "unverified_flags": [],
    }
    state = extract.run(state)
    rows = state.get("table", [])
    return (
        (rows[0] if rows else None),
        chunks,
        "; ".join(state.get("unverified_flags", [])),
    )


def run_wide(rec: dict, chunks: list[dict]) -> tuple[dict | None, list[dict], str]:
    """Тот же промпт и схема из extract.py, но все выбранные фрагменты, а не первые 5."""
    context = "\n\n".join(
        f"[{i}] {str(c.get('text', ''))[:3000]}\nURL: {c.get('url', '')}"
        for i, c in enumerate(chunks, start=1)
    )
    row: Any = (
        extract._PROMPT | get_chat_model().with_structured_output(TableRow)
    ).invoke({"question": QUESTION, "context": context})
    return (
        {**row.model_dump(), "arxiv_id": rec["arxiv_id"], "title": rec["title"]},
        chunks,
        "",
    )


def norm(s: str) -> str:
    s = (
        unicodedata.normalize("NFKC", s)
        .casefold()
        .replace("$\\infty$", "infinite")
        .replace("∞", "infinite")
    )
    s = s.replace("\\delta", "delta").replace(
        "δ", "delta"
    )  # «ΔLeakage» ≠ «Leakage»; casefold делает Δ → δ
    s = re.sub(
        r"\bscores?\b", " ", s
    )  # «F1 score» = «F1»; слитное «BERTScore» не трогаем
    return re.sub(r"[^0-9a-zа-яё+@*]", "", s)


def pred_forms(p: str) -> set[str]:
    """«Intersection over Union (IoU)» сравниваем целиком, без скобок и по содержимому скобок."""
    forms = {norm(p), norm(re.sub(r"\([^)]*\)", "", p))}
    forms.update(norm(x) for x in re.findall(r"\(([^)]*)\)", p))
    return {f for f in forms if f}


def match(
    pred: list[str], gold_field: dict, lenient: bool
) -> tuple[int, int, int, list, list]:
    gold = gold_field.get("value")
    if gold == "N/A" or not gold:
        return 0, len(pred), 0, list(pred), []
    names = {
        g: {norm(g), *(norm(a) for a in gold_field.get("aliases", {}).get(g, []))}
        for g in gold
    }
    used, fp_items = set(), []

    def find(pf: set[str], loose: bool) -> str | None:
        """Точное совпадение формы; в мягком режиме — вхождение, но только для названий от 5 символов
        и с выбором самого длинного совпавшего названия («exact selected-set accuracy» → «Selected-set accuracy»,
        а не «Accuracy»; «encyclopedic web search» не засчитывается как «Web», «1-IoU» — как «IoU»).
        Ответ не длиннее двух названий: длинное описание с перечислением — не название.
        Предпочитаем ещё не найденное значение; совпадение с уже найденным — повтор, а не FP.
        """
        best = None  # (не найдено ли ещё, длина совпавшей формы, значение)
        for g, forms in names.items():
            if pf & forms:
                score = (g not in used, 10**6)
            elif loose:
                # цифры должны совпадать: «1-Accuracy» ≠ «Accuracy», «LongBench v2» ≠ «LongBench»
                lens = [
                    len(f)
                    for f in forms
                    for n in pf
                    if len(f) >= 5
                    and len(n) >= 5
                    and len(n) <= 2 * len(f)
                    and (f in n or n in f)
                    and re.findall(r"\d", f) == re.findall(r"\d", n)
                ]
                if not lens:
                    continue
                score = (g not in used, max(lens))
            else:
                continue
            if best is None or score > best[:2]:
                best = (*score, g)
        return best[2] if best else None

    for p in pred:
        pf = pred_forms(p)
        # мягко не сравниваем перечисления («Precision, Recall, F1», «P/R/F1»): это не одно значение
        loose_ok = lenient and not re.search(r"[,;/]| and ", p)
        hit = find(pf, False) or (
            find(pf, True) if loose_ok else None
        )  # сначала точное совпадение, потом вхождение
        if hit:
            used.add(hit)
        else:
            fp_items.append(p)
    fn_items = [g for g in gold if g not in used]
    return len(used), len(fp_items), len(fn_items), fp_items, fn_items


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "P": round(p, 3),
        "R": round(r, 3),
        "F1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
        "TP": tp,
        "FP": fp,
        "FN": fn,
    }


def verified_share(row: dict, chunks: list[dict]) -> dict:
    """Доля непустых полей datasets/metrics, которые verify_citations подтвердил дословно."""
    state = {
        "retrieved_chunks": chunks,
        "claims": [],
        "table": [dict(row)],
        "citations": [],
        "unverified_flags": [],
    }
    checks = verify_citations.run(state)["table"][0]["field_verification"]
    return {f: checks.get(f) for f in FIELDS if row.get(f)}


def evaluate(
    mode: str,
    records: list[dict],
    by: dict,
    k: int,
    workers: int,
    pause: float,
    retrieval: str = "bm25",
    hybrid_resources: Any = None,
) -> dict:
    runner = run_product if mode == "product" else run_wide

    def one(rec):
        row = None
        used = chunks if False else []
        flags = ""
        err = ""
        chunks = select_chunks(
            by[rec["arxiv_id"]],
            5 if mode == "product" else k,
            retrieval=retrieval,
            hybrid_resources=hybrid_resources,
        )
        t = time.time()
        for attempt in range(
            4
        ):  # тариф NeuralDeep: 3 запроса одновременно, 10 в минуту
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
        print(
            f"  {mode} {rec['arxiv_id']} {'ОШИБКА' if err else 'ok'} {round(time.time() - t, 1)}s",
            flush=True,
        )
        return rec, (None if err else row), used, flags, err, round(time.time() - t, 1)

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, records))
    failed = [r[0]["arxiv_id"] for r in results if r[4]]
    results = [
        r for r in results if not r[4]
    ]  # упавшие вызовы не считаем «ничего не нашла»

    totals = {f"{f}_{m}": [0, 0, 0] for f in FIELDS for m in ("strict", "lenient")}
    ver = {f: [0, 0] for f in FIELDS}
    papers = []
    for rec, row, used, flags, err, sec in results:
        entry = {
            "arxiv_id": rec["arxiv_id"],
            "status": rec["status"],
            "sec": sec,
            "error": err,
            "flags": flags,
            "chunks": [c["anchor"] for c in used],
        }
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
    summary: dict[str, Any] = {key: prf(*v) for key, v in totals.items()}
    summary["verified_fields"] = {f: f"{a}/{b}" for f, (a, b) in ver.items()}
    summary["errors"] = len(failed)
    summary["failed_papers"] = failed
    summary["gold_checked"] = sum(r["status"] == "checked" for r in records)
    return {
        "mode": mode,
        "k": 5 if mode == "product" else k,
        "retrieval": retrieval,
        "n": len(papers),
        "summary": summary,
        "papers": papers,
    }


def result_path(mode: str, tag: str = "") -> Path:
    return OUT / f"extraction_{mode}{'_' + tag if tag else ''}.json"


def rescore(mode: str, records: list[dict], tag: str = "") -> dict:
    """Пересчитать сохранённые ответы модели по текущей разметке — без вызовов LLM.
    Нужно, когда разметку исправили (например, после проверки людьми)."""
    path = result_path(mode, tag)
    res = json.loads(path.read_text(encoding="utf-8"))
    gold = {r["arxiv_id"]: r for r in records}
    totals = {f"{f}_{m}": [0, 0, 0] for f in FIELDS for m in ("strict", "lenient")}
    for entry in res["papers"]:
        rec = gold.get(entry["arxiv_id"])
        if rec is None:
            continue
        entry["status"] = rec["status"]
        for f in FIELDS:
            for m in ("strict", "lenient"):
                tp, fp, fn, fpi, fni = match(
                    entry[f"{f}_pred"], rec["fields"][f], m == "lenient"
                )
                for i, v in enumerate((tp, fp, fn)):
                    totals[f"{f}_{m}"][i] += v
                if m == "lenient":
                    entry[f"{f}_FP"], entry[f"{f}_FN"] = fpi, fni
    res["summary"].update({key: prf(*v) for key, v in totals.items()})
    res["summary"]["gold_checked"] = sum(r["status"] == "checked" for r in records)
    res["summary"]["rescored_on_gold_sha256"] = hashlib.sha256(
        GOLD.read_bytes()
    ).hexdigest()
    return res


def per_paper(res: dict, gold: dict, field: str) -> dict[str, tuple[int, int, int]]:
    """Строгие TP/FP/FN по каждой статье."""
    return {
        p["arxiv_id"]: match(
            p[f"{field}_pred"], gold[p["arxiv_id"]]["fields"][field], False
        )[:3]
        for p in res["papers"]
        if p["arxiv_id"] in gold
    }


def micro_f1(rows) -> float:
    tp = sum(r[0] for r in rows)
    fp = sum(r[1] for r in rows)
    fn = sum(r[2] for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def micro_recall(rows) -> float:
    tp = sum(r[0] for r in rows)
    fn = sum(r[2] for r in rows)
    return tp / (tp + fn) if tp + fn else 0.0


def macro_f1(rows, empty_as_correct: bool) -> float:
    """Среднее F1 по статьям. Статья, где пусто и в разметке, и в ответе (TP=FP=FN=0):
    empty_as_correct=False — не учитываем; True — считаем полностью верной (F1=1)."""
    vals = []
    for tp, fp, fn in rows:
        if tp + fp + fn == 0:
            if empty_as_correct:
                vals.append(1.0)
            continue
        vals.append(2 * tp / (2 * tp + fp + fn))
    return sum(vals) / len(vals) if vals else 0.0


def stats(
    records: list[dict], tag: str = "", n_boot: int = 2000, seed: int = 0
) -> dict:
    """Строгий micro-F1 с 95% интервалом (бутстреп по статьям), macro-F1 при двух правилах для пустых статей
    и парная разница режимов wide − product на одних и тех же статьях."""
    import random

    gold = {r["arxiv_id"]: r for r in records}
    res = {
        m: json.loads(result_path(m, tag).read_text(encoding="utf-8"))
        for m in ("product", "wide")
    }
    rng = random.Random(seed)
    out = {}
    for f in FIELDS:
        rows = {m: per_paper(res[m], gold, f) for m in res}
        ids = sorted(set(rows["product"]) & set(rows["wide"]))
        boots = {m: [] for m in res}
        diff, rdiff = [], []
        for _ in range(n_boot):
            sample = [
                rng.choice(ids) for _ in ids
            ]  # одна и та же выборка статей для обоих режимов
            vals = {m: micro_f1([rows[m][i] for i in sample]) for m in res}
            for m in res:
                boots[m].append(vals[m])
            diff.append(vals["wide"] - vals["product"])
            rdiff.append(
                micro_recall([rows["wide"][i] for i in sample])
                - micro_recall([rows["product"][i] for i in sample])
            )
        ci = lambda xs: [
            round(sorted(xs)[int(0.025 * n_boot)], 3),
            round(sorted(xs)[int(0.975 * n_boot) - 1], 3),
        ]
        for m in res:
            r = [rows[m][i] for i in ids]
            out[f"{m}_{f}"] = {
                "micro_F1": round(micro_f1(r), 3),
                "micro_CI95": ci(boots[m]),
                "macro_F1_skip_empty": round(macro_f1(r, False), 3),
                "macro_F1_empty_correct": round(macro_f1(r, True), 3),
                "empty_papers": sum(1 for x in r if sum(x) == 0),
            }
        out[f"subset_{f}"] = {
            "papers_both_modes": len(ids),
            "only_product": sorted(set(rows["product"]) - set(ids)),
            "only_wide": sorted(set(rows["wide"]) - set(ids)),
        }
        out[f"diff_wide_minus_product_{f}"] = {
            "micro_F1": round(
                micro_f1([rows["wide"][i] for i in ids])
                - micro_f1([rows["product"][i] for i in ids]),
                3,
            ),
            "CI95_paired": ci(diff),
            "papers": len(ids),
            "recall_diff": round(
                micro_recall([rows["wide"][i] for i in ids])
                - micro_recall([rows["product"][i] for i in ids]),
                3,
            ),
            "recall_CI95_paired": ci(rdiff),
        }
    return out


def version_paths(label: str, tag: str = "") -> tuple[Path, Path]:
    """Файлы статистики и manifest для версии: у каждой версии свои, старые не перезаписываются."""
    suffix = label.replace(" ", "_") + ("_" + tag if tag else "")
    return OUT / f"stats_{suffix}.json", OUT / f"manifest_{suffix}.json"


def manifest(
    label: str,
    tag: str = "",
    extra: tuple[Path, ...] | list[Path] = (),
    retrieval: str = "bm25",
    model_name: str = "",
) -> dict:
    """Версии всего, от чего зависят цифры: разметка, инструкция, оценщик, ответы модели, корпус фрагментов,
    код извлечения бэкенда (только читаем, не меняем), зависимости и параметры модели — без ключа и без .env.
    """
    from backend.app.config import settings

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files = (
        [
            GOLD,
            ROOT / "docs/annotation_guide.md",
            Path(__file__),
            CHUNKS,
            ROOT / "requirements.txt",
            ROOT / "backend/app/graph/nodes/extract.py",
            ROOT / "backend/app/graph/nodes/verify_citations.py",
            ROOT / "backend/app/schemas.py",
            ROOT / "backend/app/utils/llm.py",
        ]
        + [result_path(m, tag) for m in ("product", "wide")]
        + list(extra)
    )
    return {
        "label": label,
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "note": "30 статей использовались для отладки правил разметки; это dev-набор, а не независимый тест",
        "model": {"name": model_name or settings.neuraldeep_model, "temperature": 0},
        "retrieval": {
            "method": {
                "bm25": "BM25",
                "dense": "FAISS dense embeddings",
                "hybrid": "BM25 + FAISS embeddings + RRF",
            }[retrieval],
            "embedding_model": settings.embedding_model,
            "rrf_constant": 60 if retrieval == "hybrid" else None,
            "within_paper": True,
        },
        "files": {str(p.relative_to(ROOT)): sha(p) for p in files if p.exists()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="пересчитать сохранённые ответы по текущей разметке, без LLM",
    )
    ap.add_argument(
        "--stats",
        action="store_true",
        help="интервалы, macro-F1 и парное сравнение режимов по сохранённым ответам, без LLM",
    )
    ap.add_argument(
        "--tag",
        default="",
        help="метка прогона: результаты пишутся в extraction_<режим>_<метка>.json",
    )
    ap.add_argument(
        "--label",
        default="dev v2",
        help="метка версии для manifest (manifest_<метка>.json, старые не перезаписываются)",
    )
    ap.add_argument("--mode", choices=["product", "wide", "both"], default="both")
    ap.add_argument(
        "--retrieval",
        choices=["bm25", "dense", "hybrid"],
        default="bm25",
        help="отбор фрагментов внутри статьи: bm25, dense или BM25 + embeddings через RRF",
    )
    ap.add_argument(
        "--model",
        default="qwen3.6-35b-a3b-noreason",
        help="точное имя модели NeuralDeep для fair-сравнения",
    )
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--pause",
        type=float,
        default=6.5,
        help="пауза после вызова, сек (лимит 10 запросов в минуту)",
    )
    args = ap.parse_args()

    if not args.rescore and not args.stats:
        from backend.app import config as config_module
        from backend.app.utils import llm as llm_module

        config_module.settings = replace(
            config_module.settings, neuraldeep_model=args.model
        )
        llm_module.settings = replace(llm_module.settings, neuraldeep_model=args.model)

    offline = args.rescore or args.stats
    if not offline and not llm_is_configured():
        sys.exit("Нет NEURALDEEP_* в .env")
    records = [json.loads(l) for l in GOLD.open(encoding="utf-8") if l.strip()]
    if args.limit:
        records = records[: args.limit]
    if args.stats:
        spath, mpath = version_paths(args.label, args.tag)
        existing = [p for p in (spath, mpath) if p.exists()]
        if existing:  # проверяем до любой записи: зафиксированная версия не меняется
            sys.exit(
                f"{', '.join(str(p.relative_to(ROOT)) for p in existing)} уже есть: версия «{args.label}» зафиксирована. Укажите новую --label."
            )
        if args.limit:
            sys.exit(
                "--stats считается по всем статьям: --limit с ним не используется."
            )
        st = stats(records, args.tag)
        spath.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        mpath.write_text(
            json.dumps(
                manifest(args.label, args.tag, [spath], args.retrieval, args.model),
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        for k, v in st.items():
            print(k, v)
        return
    if not args.rescore and any(
        result_path(m, args.tag).exists()
        for m in (["product", "wide"] if args.mode == "both" else [args.mode])
    ):
        sys.exit(
            f"Результаты с меткой «{args.tag or 'без метки'}» уже есть. Для нового прогона укажите новую --tag."
        )
    by = {} if args.rescore else load_chunks({r["arxiv_id"] for r in records})
    OUT.mkdir(parents=True, exist_ok=True)
    hybrid_resources = (
        load_hybrid_resources()
        if not args.rescore and args.retrieval in ("dense", "hybrid")
        else None
    )
    modes = ["product", "wide"] if args.mode == "both" else [args.mode]
    for mode in modes:
        res = (
            rescore(mode, records, args.tag)
            if args.rescore
            else evaluate(
                mode,
                records,
                by,
                args.k,
                args.workers,
                args.pause,
                retrieval=args.retrieval,
                hybrid_resources=hybrid_resources,
            )
        )
        path = result_path(mode, args.tag)
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        s = res["summary"]
        print(
            f"\n[{mode}] статей в подсчёте {res['n']}, фрагментов {res['k']}, эталон проверен людьми: {s['gold_checked']}, не удалось вызвать: {s['errors']} {s['failed_papers']}"
        )
        for f in FIELDS:
            for m in ("strict", "lenient"):
                x = s[f"{f}_{m}"]
                print(
                    f"  {f:8} {m:7} P={x['P']:.3f} R={x['R']:.3f} F1={x['F1']:.3f}  (TP {x['TP']}, FP {x['FP']}, FN {x['FN']})"
                )
        print(
            f"  подтверждено проверкой цитат: {s['verified_fields']}  -> {path.relative_to(ROOT)}"
        )


if __name__ == "__main__":
    main()
