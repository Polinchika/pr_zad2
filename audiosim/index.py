"""FAISS-индекс на уровне чанков"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List

import numpy as np
import faiss

from .config import Config


@dataclass
class TrackInfo:
    track_id: int
    title: str            
    path: str             
    duration_sec: float
    num_chunks: int


class ChunkIndex:
    """FAISS-индекс чанков с метаданными треков."""

    INDEX_FILENAME = "index.faiss"
    META_FILENAME = "meta.json"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.faiss_index: faiss.Index | None = None
        self.tracks: List[TrackInfo] = []
        # chunk_id → track_id (одна запись на каждую строку FAISS)
        self.chunk_to_track: List[int] = []
        # chunk_id → начало чанка в секундах (для диагностики)
        self.chunk_starts: List[float] = []

    # ------------------------- построение ------------------------- #
    def init_empty(self, dim: int) -> None:
        # Косинус через скалярное произведение L2-нормированных векторов.
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.tracks = []
        self.chunk_to_track = []
        self.chunk_starts = []

    def add_track(
        self,
        title: str,
        path: str,
        duration_sec: float,
        embeddings: np.ndarray,
        chunk_starts: List[float],
    ) -> None:
        """Добавляет трек и его чанк-эмбеддинги в индекс."""
        if self.faiss_index is None:
            self.init_empty(embeddings.shape[1])

        if embeddings.shape[0] == 0:
            return

        track_id = len(self.tracks)
        self.tracks.append(TrackInfo(
            track_id=track_id,
            title=title,
            path=path,
            duration_sec=float(duration_sec),
            num_chunks=int(embeddings.shape[0]),
        ))
        self.faiss_index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
        self.chunk_to_track.extend([track_id] * embeddings.shape[0])
        self.chunk_starts.extend(float(s) for s in chunk_starts)

    # ------------------------- поиск ------------------------- #
    def search_chunks(self, query_embeddings: np.ndarray, k: int):
        """Возвращает сырые результаты FAISS: (scores, chunk_ids) shape (num_query_chunks, k)."""
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            raise RuntimeError("Индекс пуст. Сначала запустите scripts/build_index.py.")
        k = min(k, self.faiss_index.ntotal)
        scores, ids = self.faiss_index.search(
            np.ascontiguousarray(query_embeddings, dtype=np.float32), k
        )
        return scores, ids

    # ------------------------- сохранение/загрузка ------------------------- #
    def save(self) -> None:
        out_dir = Path(self.cfg.index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.faiss_index is None:
            raise RuntimeError("Нельзя сохранить пустой индекс.")
        faiss.write_index(self.faiss_index, str(out_dir / self.INDEX_FILENAME))
        meta = {
            "config": {
                "sample_rate": self.cfg.sample_rate,
                "chunk_seconds": self.cfg.chunk_seconds,
                "chunk_hop_seconds": self.cfg.chunk_hop_seconds,
                "embedder": self.cfg.embedder,
                "embedding_dim": self.cfg.embedding_dim,
                "apply_bandpass_on_index": self.cfg.apply_bandpass_on_index,
                "bandpass_low_hz": self.cfg.bandpass_low_hz,
                "bandpass_high_hz": self.cfg.bandpass_high_hz,
                "target_loudness_rms": self.cfg.target_loudness_rms,
            },
            "tracks": [asdict(t) for t in self.tracks],
            "chunk_to_track": self.chunk_to_track,
            "chunk_starts": self.chunk_starts,
        }
        (out_dir / self.META_FILENAME).write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, cfg: Config) -> "ChunkIndex":
        in_dir = Path(cfg.index_dir)
        idx_path = in_dir / cls.INDEX_FILENAME
        meta_path = in_dir / cls.META_FILENAME
        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Индекс не найден в {in_dir}. Запустите scripts/build_index.py."
            )

        meta = json.loads(meta_path.read_text())

        # Восстанавливаем поля конфига, влияющие на препроцессинг запроса,
        # чтобы query-чанки формировались точно так же, как при индексации.
        saved = meta["config"]
        cfg = cfg.with_overrides(
            sample_rate=saved["sample_rate"],
            chunk_seconds=saved["chunk_seconds"],
            chunk_hop_seconds=saved["chunk_hop_seconds"],
            embedder=saved["embedder"],
            embedding_dim=saved["embedding_dim"],
            target_loudness_rms=saved["target_loudness_rms"],
        )

        ix = cls(cfg)
        ix.faiss_index = faiss.read_index(str(idx_path))
        ix.tracks = [TrackInfo(**t) for t in meta["tracks"]]
        ix.chunk_to_track = list(meta["chunk_to_track"])
        ix.chunk_starts = list(meta["chunk_starts"])
        return ix

    # ------------------------- информация ------------------------- #
    @property
    def num_tracks(self) -> int:
        return len(self.tracks)

    @property
    def num_chunks(self) -> int:
        return self.faiss_index.ntotal if self.faiss_index is not None else 0

    def summary(self) -> str:
        return (
            f"ChunkIndex: {self.num_tracks} треков, {self.num_chunks} чанков, "
            f"dim={self.cfg.embedding_dim}, embedder={self.cfg.embedder}"
        )