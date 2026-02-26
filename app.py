# app.py
import os
import time
import streamlit as st
from pipeline import (
    get_video_info,
    download_youtube_audio,
    transcribe_audio,
    translate_text,
    summarize_text_english,
    save_text_file,
    POPULAR_LANGS,
)

# ---------- Page & Styles ----------
st.set_page_config(page_title="YouTube → Transcribe, Translate & Summarize", layout="centered")
import streamlit as st

# Enhanced Custom CSS + Title Block
st.markdown(
    """
    <style>
        /* Entire app background with dark overlay */
        .stApp {
            background: 
                linear-gradient(rgba(0, 0, 0, 0.65), rgba(0, 0, 0, 0.65)), 
                url('https://img.freepik.com/premium-photo/background-colorful-design-ai-generated-best-quality-hyper-realistic-wallpaper-image_1078161-447411.jpg') no-repeat center center fixed;
            background-size: cover;
        }

        /* Title styling */
        .custom-title {
            text-align: center;
            color: #ffffff;
            font-size: 42px;
            font-weight: bold;
            margin-bottom: 8px;
        }

        /* Subtitle styling */
        .custom-subtitle {
            text-align: center;
            font-size: 18px;
            color: #f0f0f0;
            margin-top: 0px;
        }

        /* Title block container */
        .custom-container {
            background: rgba(0, 0, 0, 0.5);
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0px 3px 12px rgba(0, 0, 0, 0.3);
            margin-bottom: 20px;
        }

        /* Dark theme for text input & text area */
        .stTextInput>div>div>input,
        .stTextArea>div>div>textarea {
            background-color: rgba(30, 30, 30, 0.9);
            color: white;
            border: 1px solid #555;
            border-radius: 8px;
        }

        /* Dark theme for buttons */
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 10px 20px;
            font-weight: bold;
            cursor: pointer;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
    </style>
    <div class="custom-container">
        <h1 class="custom-title">
            ✨ "Polyglot Palette – Translate with Colors"
        </h1>
        <p class="custom-subtitle">
            ✨Making videos speak every language effortlessly✨
        </p>
    </div>
    """,
    unsafe_allow_html=True
)





st.title("🎥 YouTube → Transcribe, 🌍 Translate & 📝 Summarize")
st.caption("Lightweight pipeline: Whisper (local) + googletrans + DistilBART (free).")

# ---------- Inputs ----------
with st.container():
    url = st.text_input("Paste a YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    colA, colB, colC = st.columns([1.5, 1, 1])
    with colA:
        target_lang_name = st.selectbox(
            "Target language",
            list(POPULAR_LANGS.keys()),
            index=list(POPULAR_LANGS.keys()).index("Tamil") if "Tamil" in POPULAR_LANGS else 0
        )
        target_lang = POPULAR_LANGS[target_lang_name]
    with colB:
        whisper_size = st.selectbox(
            "Whisper model (speed vs accuracy)",
            ["tiny", "base", "small"],  # keep lightweight
            index=2  # 'small' default
        )
    with colC:
        ffmpeg_path = st.text_input("ffmpeg path (optional)", value=os.getenv("FFMPEG_PATH", ""))

    st.markdown('<div class="btn">', unsafe_allow_html=True)
    go = st.button("🚀 Run")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------- Process ----------
if go:
    if not url.strip():
        st.error("Please enter a valid YouTube URL.")
        st.stop()

    # Show video info
    with st.spinner("Fetching video info..."):
        info = get_video_info(url)
    title = info.get("title") or "Untitled video"
    thumbnail = info.get("thumbnail")
    uploader = info.get("uploader") or ""
    duration = info.get("duration")

    st.markdown("### 📺 Video")
    vcol1, vcol2 = st.columns([1, 2])
    with vcol1:
        if thumbnail:
            st.image(thumbnail, use_container_width=True)
    with vcol2:
        st.markdown(f"**{title}**")
        if uploader:
            st.caption(f"by {uploader}")
        if duration:
            mins = duration // 60
            secs = duration % 60
            st.caption(f"Duration: {mins}m {secs}s")

    progress = st.progress(0)

    # 1) Download audio (mp3)
    st.markdown("### 📥 Download")
    try:
        with st.spinner("Downloading audio..."):
            audio_path = download_youtube_audio(url, output_dir="downloads", ffmpeg_location=ffmpeg_path or None)
        st.success(f"Audio downloaded: `{os.path.basename(audio_path)}`")
        progress.progress(20)
    except Exception as e:
        st.error(f"Download failed: {e}")
        st.stop()

    # 2) Transcribe
    st.markdown("### 🗣️ Transcription")
    try:
        with st.spinner("Transcribing with Whisper (auto language detection)..."):
            transcript, detected_lang = transcribe_audio(audio_path, whisper_size=whisper_size)
        st.info(f"Detected source language: **{detected_lang}**")
        st.text_area("Transcription (original language)", transcript[:8000], height=220)
        progress.progress(50)
    except Exception as e:
        st.error(f"Transcription failed: {e}")
        st.stop()

    # 3) Translation (full transcript) → target language
    st.markdown("### 🌐 Translation")
    try:
        with st.spinner(f"Translating transcript → {target_lang_name} ..."):
            translated_full = translate_text(transcript, target_lang)
        st.text_area(f"Translated transcript ({target_lang_name})", translated_full[:8000], height=220)
        progress.progress(70)
    except Exception as e:
        st.error(f"Translation failed: {e}")
        st.stop()

    # 4) Summarization (final summary in target language)
    # For best quality, summarize in English, then translate the summary -> target language
    st.markdown("### 📝 Summary")
    try:
        with st.spinner("Summarizing (English)…"):
            # If the detected language isn't English, translate transcript to English first for better summarization
            transcript_for_summary = transcript
            if detected_lang.lower() != "en":
                transcript_for_summary = translate_text(transcript, "en")

            summary_en = summarize_text_english(transcript_for_summary, max_len=150, min_len=40)

        with st.spinner(f"Translating summary → {target_lang_name} …"):
            summary_target = translate_text(summary_en, target_lang)

        tabs = st.tabs(["Summary (Target Language)", "Summary (English)"])
        with tabs[0]:
            st.text_area(f"Summary in {target_lang_name}", summary_target, height=160)
        with tabs[1]:
            st.text_area("Summary in English", summary_en, height=160)

        progress.progress(90)
    except Exception as e:
        st.error(f"Summarization failed: {e}")
        st.stop()

    # 5) Downloads
    st.markdown("### ⬇️ Downloads")
    os.makedirs("outputs", exist_ok=True)
    base_id = os.path.splitext(os.path.basename(audio_path))[0]
    trans_path = os.path.join("outputs", f"{base_id}_transcript_{detected_lang}.txt")
    trans_trg_path = os.path.join("outputs", f"{base_id}_translated_{target_lang}.txt")
    sum_en_path = os.path.join("outputs", f"{base_id}_summary_en.txt")
    sum_trg_path = os.path.join("outputs", f"{base_id}_summary_{target_lang}.txt")

    save_text_file(transcript, trans_path)
    save_text_file(translated_full, trans_trg_path)
    save_text_file(summary_en, sum_en_path)
    save_text_file(summary_target, sum_trg_path)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.download_button("Transcript (orig)", data=open(trans_path, "rb").read(),
                           file_name=os.path.basename(trans_path), mime="text/plain")
    with c2:
        st.download_button(f"Transcript ({target_lang})", data=open(trans_trg_path, "rb").read(),
                           file_name=os.path.basename(trans_trg_path), mime="text/plain")
    with c3:
        st.download_button("Summary (EN)", data=open(sum_en_path, "rb").read(),
                           file_name=os.path.basename(sum_en_path), mime="text/plain")
    with c4:
        st.download_button(f"Summary ({target_lang})", data=open(sum_trg_path, "rb").read(),
                           file_name=os.path.basename(sum_trg_path), mime="text/plain")

    progress.progress(100)
    st.success("✅ All done!")
