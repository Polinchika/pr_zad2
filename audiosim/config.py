"""Глобальная конфигурация сервиса поиска похожих аудиозаписей.

Все параметры обработки звука собраны здесь, чтобы гарантировать
идентичный препроцессинг при индексации и при запросе.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
TRACKS_DIR = DATA_DIR / "tracks"


@dataclass
class Config:
    # ---- Предобработка аудио ----
    sample_rate: int = 32000           
    mono: bool = True
    target_loudness_rms: float = 0.1   # целевой RMS при мягкой нормализации

    # ---- Нарезка на чанки ----
    chunk_seconds: float = 6.0         # длина окна, передаваемого в эмбеддер
    chunk_hop_seconds: float = 3.0     # шаг окна (перекрытие 50% по умолчанию)
    min_chunk_seconds: float = 2.0     # чанки короче этого значения отбрасываются
    max_query_chunks: int = 30         # ограничение числа чанков для длинных запросов

    # ---- Эмбеддер ----
    embedder: str = "stats"
    embedding_dim: int = 140           # 140 для stats

    # ---- Препроцессинг для диктофонных записей ----
    # Полосовой фильтр перед эмбеддингом подавляет микрофонный гул и шипение.
    bandpass_low_hz: float = 80.0
    bandpass_high_hz: float = 12000.0
    apply_bandpass_on_query: bool = True   # фильтр применяется к запросу
    apply_bandpass_on_index: bool = False  # индекс строится без фильтра

    # ---- Поиск ----
    top_n: int = 5                     # итоговое количество возвращаемых треков
    candidates_per_chunk: int = 20     # FAISS top-k на один query-чанк
    score_aggregation: str = "sum"     # "sum" | "max" | "mean"

    # ---- Индекс ----
    index_dir: Path = field(default_factory=lambda: INDEX_DIR)
    tracks_dir: Path = field(default_factory=lambda: TRACKS_DIR)

    # ---- Производительность ----
    device: str = "cpu"                
    batch_size: int = 16

    def with_overrides(self, **kwargs) -> "Config":
        """Возвращает новый Config с переопределёнными полями."""
        data = self.__dict__.copy()
        data.update(kwargs)
        return Config(**data)