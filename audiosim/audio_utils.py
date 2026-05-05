"""Загрузка, предобработка и нарезка аудио.

Пайплайны индексации и запроса вызывают эти функции совместно, чтобы
гарантировать идентичный препроцессинг
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt

from .config import Config


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm", ".au"}


def load_audio(path: str | Path, cfg: Config) -> np.ndarray:
    """Загружает аудиофайл как mono float32 с частотой cfg.sample_rate.

    Использует librosa, которая поддерживает MP3, WAV, FLAC, OGG, AU и др.
    """
    y, _ = librosa.load(str(path), sr=cfg.sample_rate, mono=cfg.mono)
    return y.astype(np.float32, copy=False)


def load_from_bytes(data: bytes, cfg: Config) -> np.ndarray:
    """Загружает аудио из байтового буфера в памяти (используется веб-UI)."""
    import io
    import soundfile as sf

    try:
        audio, sr_orig = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:
        # Запасной путь для форматов, которые soundfile не декодирует
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            return load_audio(tmp.name, cfg)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr_orig != cfg.sample_rate:
        audio = librosa.resample(audio, orig_sr=sr_orig, target_sr=cfg.sample_rate)
    return audio.astype(np.float32, copy=False)


def normalize_loudness(y: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Мягкая нормализация сигнала до целевого RMS. Устойчива к тишине."""
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    if rms < 1e-6:
        return y
    gain = target_rms / rms
    # Ограничиваем усиление, чтобы не «накачивать» шумовое дно тихих записей
    gain = min(gain, 20.0)
    out = y * gain
    # Мягкое ограничение в [-1, 1] через tanh
    return np.tanh(out).astype(np.float32, copy=False)


def bandpass_filter(
    y: np.ndarray, sr: int, low_hz: float, high_hz: float
) -> np.ndarray:
    """Zero-phase полосовой фильтр Баттерворта. Подавляет диктофонный гул и шипение."""
    nyq = 0.5 * sr
    low = max(low_hz, 1.0) / nyq
    high = min(high_hz, nyq - 1.0) / nyq
    if not (0 < low < high < 1.0):
        return y
    sos = butter(N=4, Wn=[low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32, copy=False)


def trim_silence(y: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Обрезает ведущую и завершающую тишину."""
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed if trimmed.size > 0 else y


def preprocess(y: np.ndarray, cfg: Config, is_query: bool) -> np.ndarray:
    """Полная цепочка предобработки. Одинакова для индекса и запроса, кроме опционального bandpass."""
    if y.size == 0:
        return y
    y = trim_silence(y)
    apply_bp = (cfg.apply_bandpass_on_query if is_query
                else cfg.apply_bandpass_on_index)
    if apply_bp:
        y = bandpass_filter(y, cfg.sample_rate, cfg.bandpass_low_hz, cfg.bandpass_high_hz)
    y = normalize_loudness(y, cfg.target_loudness_rms)
    return y


def chunk_audio(
    y: np.ndarray, cfg: Config, is_query: bool = False
) -> Iterator[Tuple[float, np.ndarray]]:
    """Генерирует кортежи (start_seconds, chunk) для всего аудио.

    Использует окно фиксированной длины с шагом chunk_hop_seconds.
    Последний чанк дополняется нулями, чтобы даже короткий запрос (4 с)
    дал хотя бы один чанк и вернул результат.
    """
    sr = cfg.sample_rate
    chunk_len = int(round(cfg.chunk_seconds * sr))
    hop_len = max(1, int(round(cfg.chunk_hop_seconds * sr)))
    min_len = int(round(cfg.min_chunk_seconds * sr))

    if y.size < min_len:
        # Дополняем нулями и отдаём единственный чанк
        pad = np.zeros(chunk_len, dtype=np.float32)
        pad[: y.size] = y
        yield 0.0, pad
        return

    n_emitted = 0
    cap = cfg.max_query_chunks if is_query else 10**9
    for start in range(0, max(1, y.size - min_len + 1), hop_len):
        end = start + chunk_len
        if end <= y.size:
            chunk = y[start:end]
        else:
            chunk = np.zeros(chunk_len, dtype=np.float32)
            chunk[: y.size - start] = y[start:]
        yield start / sr, chunk
        n_emitted += 1
        if n_emitted >= cap:
            break


def iter_track_files(root: str | Path) -> Iterator[Path]:
    """Рекурсивно обходит директорию и возвращает аудиофайлы в детерминированном порядке."""
    root = Path(root)
    files = [p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    for p in sorted(files):
        yield p