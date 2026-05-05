"""Сборка FAISS-индекса чанков из директории аудиофайлов.

Использование:
    python -m scripts.build_index --tracks data/tracks --out data/index
    python -m scripts.build_index --embedder stats
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from audiosim.audio_utils import (
    chunk_audio,
    iter_track_files,
    load_audio,
    preprocess,
)
from audiosim.config import Config, INDEX_DIR, TRACKS_DIR
from audiosim.embedder import build_embedder
from audiosim.index import ChunkIndex


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Сборка FAISS-индекса для поиска похожих аудио")
    p.add_argument("--tracks", type=Path, default=TRACKS_DIR,
                   help="Директория с аудиофайлами (обходится рекурсивно).")
    p.add_argument("--out", type=Path, default=INDEX_DIR,
                   help="Куда записать index.faiss + meta.json.")
    p.add_argument("--embedder", choices=["panns", "stats"], default="stats",
                   help="Бэкенд извлечения признаков.")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--chunk-seconds", type=float, default=6.0)
    p.add_argument("--chunk-hop-seconds", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--apply-bandpass", action="store_true",
                   help="Применять полосовой фильтр при индексации (по умолчанию только при запросе).")
    p.add_argument("--limit", type=int, default=None,
                   help="Индексировать только первые N файлов (для быстрых экспериментов).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config(
        embedder=args.embedder,
        device=args.device,
        chunk_seconds=args.chunk_seconds,
        chunk_hop_seconds=args.chunk_hop_seconds,
        batch_size=args.batch_size,
        apply_bandpass_on_index=args.apply_bandpass,
        index_dir=args.out,
        tracks_dir=args.tracks,
    )

    files = list(iter_track_files(args.tracks))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"[!] Аудиофайлы не найдены в {args.tracks}", file=sys.stderr)
        print("    Положите .wav/.mp3/.flac/.au файлы туда и повторите.", file=sys.stderr)
        return 1

    print(f"Найдено {len(files)} аудиофайлов в {args.tracks}")
    print(f"Загрузка эмбеддера: {cfg.embedder} (device={cfg.device})")
    embedder = build_embedder(cfg)
    print(f"  размерность эмбеддинга = {embedder.dim}")

    index = ChunkIndex(cfg)
    index.init_empty(embedder.dim)

    t0 = time.time()
    failed: list[tuple[Path, str]] = []
    total_chunks = 0

    for path in tqdm(files, desc="Индексация", unit="трек"):
        try:
            y = load_audio(path, cfg)
            duration = len(y) / cfg.sample_rate
            y = preprocess(y, cfg, is_query=False)
            chunks_with_starts = list(chunk_audio(y, cfg, is_query=False))
            if not chunks_with_starts:
                failed.append((path, "нет чанков"))
                continue
            starts = [s for s, _ in chunks_with_starts]
            chunks = [c for _, c in chunks_with_starts]
            embeddings = embedder.embed_chunks(chunks)

            # Сохраняем путь относительно корня проекта для переносимости
            try:
                rel = str(path.resolve().relative_to(Path.cwd().resolve()))
            except ValueError:
                rel = str(path)

            index.add_track(
                title=path.stem,
                path=rel,
                duration_sec=duration,
                embeddings=embeddings,
                chunk_starts=starts,
            )
            total_chunks += embeddings.shape[0]
        except Exception as e:
            failed.append((path, str(e)))

    elapsed = time.time() - t0
    print(f"\nПроиндексировано {index.num_tracks} треков ({total_chunks} чанков) "
          f"за {elapsed:.1f} с "
          f"({elapsed / max(1, index.num_tracks):.2f} с/трек)")
    if failed:
        print(f"[!] Ошибок при обработке: {len(failed)}")
        for p, msg in failed[:10]:
            print(f"    - {p.name}: {msg}")
        if len(failed) > 10:
            print(f"    ... и ещё {len(failed) - 10}")

    if index.num_tracks == 0:
        print("[!] Нечего сохранять — индекс пуст.", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    index.save()
    print(f"\nИндекс сохранён в {args.out}/")
    print(f"  {index.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
