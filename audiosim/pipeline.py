"""End-to-end пайплайн запроса: байты/путь → ранжированный список похожих треков.

Пайплайн оркестрирует модули audio_utils → embedder → index и агрегирует
результаты на уровне чанков в оценки на уровне треков. Один инстанс
SearchPipeline переиспользуется в CLI и в Streamlit-приложении.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from .audio_utils import (
    chunk_audio,
    load_audio,
    load_from_bytes,
    preprocess,
)
from .config import Config
from .embedder import build_embedder
from .index import ChunkIndex


@dataclass
class MatchedChunk:
    """Одно совпадение (query-чанк → индексированный чанк), для диагностики."""
    query_start_sec: float
    track_chunk_start_sec: float
    score: float


@dataclass
class SearchResult:
    rank: int
    track_id: int
    title: str
    path: str
    duration_sec: float
    confidence: float           # нормализовано в [0, 1]
    raw_score: float            # агрегированная сумма/макс/среднее косинусов
    num_matched_chunks: int     # сколько query-чанков проголосовали за этот трек
    best_match: MatchedChunk    # лучшее совпадение отдельных чанков


class SearchPipeline:
    """Загружает индекс и эмбеддер один раз, затем обслуживает множество запросов."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        # Сначала загружаем индекс — он может переопределить выбор эмбеддера в cfg,
        # чтобы он совпадал с тем, который использовался при индексации.
        self.index = ChunkIndex.load(self.cfg)
        self.cfg = self.index.cfg
        self.embedder = build_embedder(self.cfg)

    # ----------------------- публичный API ----------------------- #
    def search_path(self, path: str | Path, top_n: int | None = None) -> List[SearchResult]:
        y = load_audio(path, self.cfg)
        return self._search_audio(y, top_n)

    def search_bytes(self, data: bytes, top_n: int | None = None) -> List[SearchResult]:
        y = load_from_bytes(data, self.cfg)
        return self._search_audio(y, top_n)

    def search_array(self, y: np.ndarray, top_n: int | None = None) -> List[SearchResult]:
        return self._search_audio(y, top_n)

    # ----------------------- внутренняя логика ----------------------- #
    def _search_audio(self, y: np.ndarray, top_n: int | None) -> List[SearchResult]:
        top_n = top_n or self.cfg.top_n

        y = preprocess(y, self.cfg, is_query=True)
        chunks_with_starts = list(chunk_audio(y, self.cfg, is_query=True))
        if not chunks_with_starts:
            return []

        starts = np.array([s for s, _ in chunks_with_starts], dtype=np.float32)
        chunks = [c for _, c in chunks_with_starts]
        embeddings = self.embedder.embed_chunks(chunks)

        scores, chunk_ids = self.index.search_chunks(
            embeddings, k=self.cfg.candidates_per_chunk
        )
        # scores: (num_query_chunks, k)   chunk_ids: то же shape

        return self._aggregate(starts, scores, chunk_ids, top_n)

    def _aggregate(
        self,
        query_starts: np.ndarray,
        scores: np.ndarray,
        chunk_ids: np.ndarray,
        top_n: int,
    ) -> List[SearchResult]:
        """Агрегирует голоса чанков в оценки на уровне трека."""
        per_track_total: dict[int, float] = {}
        per_track_max: dict[int, float] = {}
        per_track_count: dict[int, int] = {}
        per_track_best: dict[int, MatchedChunk] = {}

        chunk_to_track = self.index.chunk_to_track
        chunk_starts = self.index.chunk_starts

        num_q, k = scores.shape
        for qi in range(num_q):
            # Для одного query-чанка каждый трек-кандидат учитывается не более одного раза
            # (берётся лучший хит по треку), чтобы трек с повторяющимися паттернами
            # не доминировал через почти дублирующиеся чанки.
            seen_in_this_query = set()
            for j in range(k):
                cid = int(chunk_ids[qi, j])
                if cid < 0:
                    continue
                tid = chunk_to_track[cid]
                if tid in seen_in_this_query:
                    continue
                seen_in_this_query.add(tid)

                s = float(scores[qi, j])
                per_track_total[tid] = per_track_total.get(tid, 0.0) + s
                if s > per_track_max.get(tid, -1.0):
                    per_track_max[tid] = s
                    per_track_best[tid] = MatchedChunk(
                        query_start_sec=float(query_starts[qi]),
                        track_chunk_start_sec=float(chunk_starts[cid]),
                        score=s,
                    )
                per_track_count[tid] = per_track_count.get(tid, 0) + 1

        if not per_track_total:
            return []

        # Выбор агрегатора
        if self.cfg.score_aggregation == "max":
            agg = per_track_max
        elif self.cfg.score_aggregation == "mean":
            agg = {t: per_track_total[t] / per_track_count[t] for t in per_track_total}
        else:  # "sum"
            agg = per_track_total

        # Нормализация confidence:
        #   * "sum"  → делим на число query-чанков, чтобы получить
        #              «средний лучший косинус на чанк»
        if self.cfg.score_aggregation == "sum":
            denom = max(1, num_q)
            confidence = {t: max(0.0, min(1.0, agg[t] / denom)) for t in agg}
        else:
            confidence = {t: max(0.0, min(1.0, agg[t])) for t in agg}

        # Сортируем треки по агрегированной оценке и формируем результаты
        ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        results: List[SearchResult] = []
        for rank, (tid, raw) in enumerate(ranked, start=1):
            t = self.index.tracks[tid]
            results.append(SearchResult(
                rank=rank,
                track_id=tid,
                title=t.title,
                path=t.path,
                duration_sec=t.duration_sec,
                confidence=float(confidence[tid]),
                raw_score=float(raw),
                num_matched_chunks=int(per_track_count[tid]),
                best_match=per_track_best[tid],
            ))
        return results