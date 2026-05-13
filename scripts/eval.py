"""Оценка совпадения категорий при поиске по базе.

Для каждого трека из индекса выполняет поиск по самому себе,
исключается собственное совпадение и проверяется, совпадает ли жанр
запроса с жанром найденного трека.

Категория извлекается из имени файла (blues_blues.00000 → blues)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audiosim.audio_utils import load_audio
from audiosim.config import Config
from audiosim.index import TrackInfo
from audiosim.pipeline import SearchPipeline


def get_category(track: TrackInfo) -> str:
    """Извлекает жанровую категорию из метаданных трека"""
    return track.title.split("_")[0]


def main() -> int:
    p = argparse.ArgumentParser(description="Оценка совпадения категорий при поиске по базе")
    p.add_argument("--num-queries", type=int, default=None,
                   help="Сколько треков проверить (по умолчанию — все)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    pipeline = SearchPipeline(Config())
    ix = pipeline.index
    cfg = pipeline.cfg
    print(ix.summary())
    if ix.num_tracks == 0:
        print("Индекс пуст", file=sys.stderr)
        return 1
    print()

    # Выбираем треки для оценки
    rng = np.random.default_rng(args.seed)
    n_total = ix.num_tracks
    if args.num_queries is None or args.num_queries >= n_total:
        indices = list(range(n_total))
    else:
        indices = rng.choice(n_total, size=args.num_queries, replace=False).tolist()

    hits1 = hits5 = skipped = 0
    per_cat: dict[str, dict[str, int]] = {}  # category → {"hits1": int, "total": int}

    for idx in indices:
        track = ix.tracks[idx]
        path = Path(track.path)
        if not path.exists():
            skipped += 1
            continue

        query_cat = get_category(track)
        y = load_audio(path, cfg)

        # top_n=6, чтобы после исключения self осталось минимум 5 результатов
        results = pipeline.search_array(y, top_n=6)
        results = [r for r in results if r.track_id != track.track_id]
        if not results:
            skipped += 1
            continue

        top1_cat = get_category(ix.tracks[results[0].track_id])
        top5_cats = [get_category(ix.tracks[r.track_id]) for r in results[:5]]

        match1 = top1_cat == query_cat
        match5 = query_cat in top5_cats
        hits1 += int(match1)
        hits5 += int(match5)

        stat = per_cat.setdefault(query_cat, {"hits1": 0, "total": 0})
        stat["hits1"] += int(match1)
        stat["total"] += 1

        flag = "+" if match1 else "-"
        print(f" {flag} {query_cat:10s} {track.title[:35]:35s}"
              f" [{top1_cat}] {results[0].title[:25]} ({results[0].confidence:.2f})")

    n = sum(s["total"] for s in per_cat.values())
    if n == 0:
        print("Нет обработанных треков", file=sys.stderr)
        return 1

    print(f"\nОбработано: {n}  |  пропущено: {skipped}")
    print(f"Category-Accuracy@1 = {hits1 / n:.2%} ({hits1}/{n})")
    print(f"Category-Accuracy@5 = {hits5 / n:.2%} ({hits5}/{n})")

    print("\nПо категориям (Accuracy@1):")
    for cat in sorted(per_cat):
        s = per_cat[cat]
        bar = "█" * int(s["hits1"] / s["total"] * 20)
        print(f"  {cat:15s} {s['hits1']:3d}/{s['total']:3d} = {s['hits1'] / s['total']:6.1%}  {bar}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
