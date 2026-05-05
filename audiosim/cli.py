"""Интерфейс командной строки.

    # Поиск похожих треков по аудиофайлу (mp3/wav/...)
    python -m audiosim.cli search /path/to/query.wav --top 5

    # Информация об индексе
    python -m audiosim.cli info
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config
from .pipeline import SearchPipeline


def _fmt_time(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m}:{s:02d}"


def cmd_search(args: argparse.Namespace) -> int:
    cfg = Config(top_n=args.top, device=args.device)
    pipeline = SearchPipeline(cfg)
    print(pipeline.index.summary())
    print()

    path = Path(args.query)
    if not path.exists():
        print(f"[!] Файл не найден: {path}", file=sys.stderr)
        return 1

    print(f"Запрос: {path}")
    results = pipeline.search_path(path, top_n=args.top)
    if not results:
        print("Результатов нет.")
        return 0

    print(f"\nТоп-{len(results)} совпадений:\n")
    print(f"  {'#':>2}  {'уверенность':>11}  {'чанков':>6}  {'запрос':>14}  {'трек':>14}  название")
    print("  " + "-" * 92)
    for r in results:
        bm = r.best_match
        print(f"  {r.rank:>2}  "
              f"{r.confidence:>11.3f}  "
              f"{r.num_matched_chunks:>6d}  "
              f"{_fmt_time(bm.query_start_sec):>14}  "
              f"{_fmt_time(bm.track_chunk_start_sec):>14}  "
              f"{r.title}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    cfg = Config()
    pipeline = SearchPipeline(cfg)
    ix = pipeline.index
    print(ix.summary())
    print(f"  index_dir = {pipeline.cfg.index_dir}")
    print(f"  sample_rate = {pipeline.cfg.sample_rate}")
    print(f"  chunk_seconds = {pipeline.cfg.chunk_seconds}")
    print(f"  chunk_hop_seconds = {pipeline.cfg.chunk_hop_seconds}")
    print(f"  embedder = {pipeline.cfg.embedder}")
    if args.list:
        print("\nТреки в индексе:")
        for t in ix.tracks:
            print(f"  [{t.track_id:4d}] {t.title}  ({t.num_chunks} чанков, "
                  f"{_fmt_time(t.duration_sec)})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="audiosim", description="Поиск похожих аудиозаписей")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("search", help="Найти похожие треки для запросного аудиофайла")
    sp.add_argument("query", help="Путь к запросному аудио (.wav/.mp3/.m4a/...)")
    sp.add_argument("--top", type=int, default=5)
    sp.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    sp.set_defaults(func=cmd_search)

    ip = sub.add_parser("info", help="Показать статистику загруженного индекса")
    ip.add_argument("--list", action="store_true", help="Вывести список всех треков")
    ip.set_defaults(func=cmd_info)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())