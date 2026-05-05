"""Извлечение признаков (аудио → вектор фиксированной длины).

StatsEmbedder  — librosa-признаки: MFCC + chroma + спектральные статистики, 140-мерный.
Работает на чистом CPU без скачивания модели. Достаточен для
демонстрации пайплайна; заметно менее устойчив к телефонному шуму.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from .config import Config


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim == 1:
        n = np.linalg.norm(x) + eps
        return (x / n).astype(np.float32, copy=False)
    n = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return (x / n).astype(np.float32, copy=False)


class BaseEmbedder(ABC):
    dim: int

    @abstractmethod
    def embed_chunks(self, chunks: List[np.ndarray]) -> np.ndarray:
        """Принимает список mono-чанков с частотой cfg.sample_rate; возвращает (N, dim) float32."""

# Статистический эмбеддер
class StatsEmbedder(BaseEmbedder):
    dim = 140

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _features_for_chunk(self, y: np.ndarray) -> np.ndarray:
        import librosa

        sr = self.cfg.sample_rate
        n_fft = 2048
        hop = 512

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=n_fft, hop_length=hop)
        dmfcc = librosa.feature.delta(mfcc)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
        try:
            tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        except Exception:
            tonnetz = np.zeros((6, 1), dtype=np.float32)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
        zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=hop)

        def stats(m: np.ndarray) -> np.ndarray:
            return np.concatenate([m.mean(axis=1), m.std(axis=1)])

        scalars = np.stack([centroid[0], bandwidth[0], rolloff[0], zcr[0]])

        feats = np.concatenate([
            stats(mfcc), stats(dmfcc), stats(chroma),
            stats(contrast), stats(tonnetz), stats(scalars),
        ]).astype(np.float32)

        if feats.size < self.dim:
            feats = np.pad(feats, (0, self.dim - feats.size))
        else:
            feats = feats[: self.dim]
        return feats

    def embed_chunks(self, chunks: List[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.stack([self._features_for_chunk(c) for c in chunks], axis=0)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return _l2_normalize(out)


def build_embedder(cfg: Config) -> BaseEmbedder:
    if cfg.embedder == "stats":
        emb = StatsEmbedder(cfg)
    else:
        raise ValueError(f"Неизвестный эмбеддер: {cfg.embedder}")
    # Обновляем cfg.embedding_dim до фактической размерности (нужно для индекса)
    cfg.embedding_dim = emb.dim
    return emb