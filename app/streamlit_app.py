from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audiosim.config import Config
from audiosim.pipeline import SearchPipeline


# -------------------- page setup -------------------- #
st.set_page_config(page_title="Поиск похожей музыки", page_icon="🎧", layout="wide")
st.title("🎧 Поиск похожей музыки")
st.caption(
    "Загрузите фрагмент или запишите аудио с микрофона — сервис найдёт "
    "наиболее похожие треки из проиндексированной базы."
)


# -------------------- pipeline (cached, loaded once) -------------------- #
@st.cache_resource(show_spinner="Загрузка индекса и эмбеддера...")
def get_pipeline() -> SearchPipeline:
    return SearchPipeline(Config())


try:
    pipeline = get_pipeline()
except FileNotFoundError as e:
    st.error(str(e))
    st.info(
        "Сначала соберите индекс:\n\n"
        "```bash\n"
        "python -m scripts.build_index --tracks data/tracks\n"
        "```"
    )
    st.stop()

with st.sidebar:
    st.subheader("Индекс")
    ix = pipeline.index
    st.write(f"**Треки:** {ix.num_tracks}")
    st.write(f"**Чанки:** {ix.num_chunks}")
    st.write(f"**Эмбеддер:** `{pipeline.cfg.embedder}` (dim={pipeline.cfg.embedding_dim})")
    st.write(f"**Окно:** {pipeline.cfg.chunk_seconds} с, "
             f"шаг {pipeline.cfg.chunk_hop_seconds} с")
    top_n = st.slider("Количество результатов", 1, 20, 5)
    with st.expander("Треки в индексе", expanded=False):
        for t in ix.tracks[:200]:
            st.text(f"[{t.track_id:4d}] {t.title}")
        if ix.num_tracks > 200:
            st.caption(f"... и ещё {ix.num_tracks - 200}")


# -------------------- input modes -------------------- #
tab_upload, tab_mic = st.tabs(["Загрузить файл", "Записать с микрофона"])

audio_bytes: bytes | None = None
source_label = ""

with tab_upload:
    st.markdown(
        "Выберите файл `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg` или `.webm`. "
        "**Для демонстрации с диктофона:** запишите фрагмент на телефон, "
        "передайте файл на компьютер и загрузите его здесь."
    )
    uploaded = st.file_uploader(
        "Аудиофайл",
        type=["wav", "mp3", "m4a", "flac", "ogg", "webm", "aac"],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        audio_bytes = uploaded.read()
        source_label = uploaded.name
        st.audio(audio_bytes)

with tab_mic:
    st.markdown(
        "Поднесите телефон к микрофону ноутбука, нажмите **Начать запись**, "
        "воспроизведите 10–15 секунд трека, затем нажмите **Стоп**."
    )

    rec_bytes: bytes | None = None
    try:
        from streamlit_mic_recorder import mic_recorder
        rec = mic_recorder(
            start_prompt="🎙 Начать запись",
            stop_prompt="⏹ Стоп",
            just_once=False,
            use_container_width=True,
            format="webm",
            key="mic_rec",
        )
        if rec is not None and rec.get("bytes"):
            rec_bytes = rec["bytes"]
    except Exception:
        st.info("Используется встроенный ввод аудио браузера.")
        ai = st.audio_input("Запись запроса")
        if ai is not None:
            rec_bytes = ai.read()

    if rec_bytes:
        audio_bytes = rec_bytes
        source_label = f"запись-с-микрофона-{int(time.time())}"
        st.audio(audio_bytes)


# -------------------- run query -------------------- #
st.divider()

run = st.button("🔍 Найти похожие треки", type="primary",
                disabled=audio_bytes is None,
                use_container_width=True)

if run and audio_bytes is not None:
    with st.spinner("Вычисление эмбеддингов и поиск по индексу..."):
        t0 = time.time()
        try:
            results = pipeline.search_bytes(audio_bytes, top_n=top_n)
        except Exception as e:
            st.exception(e)
            st.stop()
        elapsed = (time.time() - t0) * 1000

    st.success(f"Найдено совпадений: {len(results)}  ·  время: {elapsed:.0f} мс  ·  запрос: `{source_label}`")

    if not results:
        st.warning("Совпадений не найдено — попробуйте более длинную запись или проверьте индекс.")
    else:
        for r in results:
            with st.container(border=True):
                cols = st.columns([1, 4, 2, 2])
                cols[0].metric("Место", f"#{r.rank}")
                cols[1].markdown(f"**{r.title}**\n\n`{r.path}`")
                cols[2].metric("Уверенность", f"{r.confidence:.3f}")
                cols[3].metric("Совпавших чанков", r.num_matched_chunks)

                bm = r.best_match
                st.caption(
                    f"Лучшее совпадение чанков: запрос @ "
                    f"{bm.query_start_sec:.1f} с ↔ трек @ "
                    f"{bm.track_chunk_start_sec:.1f} с "
                    f"(косинус = {bm.score:.3f})"
                )

                # Inline-play the matched track if the file is still present
                track_path = Path(r.path)
                if track_path.exists():
                    try:
                        if track_path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}:
                            st.audio(track_path.read_bytes())
                        else:
                            # transcode to WAV in-memory via soundfile.
                            import io
                            import soundfile as sf
                            data, sr = sf.read(str(track_path))
                            buf = io.BytesIO()
                            sf.write(buf, data, sr, format="WAV")
                            st.audio(buf.getvalue(), format="audio/wav")
                    except Exception:
                        pass
                else:
                    st.caption(f"Файл не найден по пути `{r.path}`")
