"""Отбирает статьи для эталона: случайно, с фиксированным seed, только с HTML-версией полного текста.

    python scripts/select_gold.py            # 30 статей -> data/gold/selection.csv (dev-набор)
    python scripts/select_gold.py --n 15 --seed 2026 --exclude data/gold/selection.csv --out data/gold/selection_test.csv
                                             # тестовый набор без пересечения с dev

Повторный запуск с тем же seed даёт тот же список. Разметчики назначаются по кругу.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FT_LOG = ROOT / "data/processed/fulltext_log.jsonl"
PAPERS = ROOT / "data/processed/papers.parquet"
OUT = ROOT / "data/gold/selection.csv"
EXAMPLE_IDS = {"2602.03442"}  # образец из gold_example.jsonl, в выборку не берём
ANNOTATORS = ["Участник 1", "Участник 2", "Участник 3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=[], help="CSV/JSONL с arxiv_id, которые нельзя брать (например, dev-набор)")
    ap.add_argument("--out", default=str(OUT.relative_to(ROOT)))
    args = ap.parse_args()
    out = ROOT / args.out
    excluded = set(EXAMPLE_IDS)
    for path in args.exclude:
        text = (ROOT / path).read_text(encoding="utf-8")
        if path.endswith(".csv"):
            excluded |= {row["arxiv_id"] for row in csv.DictReader(text.splitlines())}
        else:
            excluded |= {json.loads(l)["arxiv_id"] for l in text.splitlines() if l.strip()}

    log = [json.loads(line) for line in FT_LOG.open(encoding="utf-8") if line.strip()]
    html_ids = sorted({r["arxiv_id"] for r in log if r.get("format") == "html" and r.get("n_chunks")} - excluded)
    picked = random.Random(args.seed).sample(html_ids, args.n)

    papers = pd.read_parquet(PAPERS).set_index("arxiv_id")
    licenses = {r["arxiv_id"]: r.get("license", "") for r in log}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arxiv_id", "title", "html_url", "license", "annotator"])
        for i, aid in enumerate(picked):
            w.writerow([aid, papers.at[aid, "title"], f"https://arxiv.org/html/{aid}", licenses[aid], ANNOTATORS[i % len(ANNOTATORS)]])
    print(f"Из {len(html_ids)} статей с HTML (исключено {len(excluded)}) отобрано {len(picked)} (seed {args.seed}) -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
