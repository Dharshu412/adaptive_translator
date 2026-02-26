# pipeline.py
import os
import re
import math
import pathlib
from typing import Tuple, Dict, Any, Optional, List

import yt_dlp
import whisper
from googletrans import Translator
from transformers import pipeline as hf_pipeline


# ---------------------------
# Global singletons (lazy-loaded)
# ---------------------------
_WHISPER = None
_SUMMARIZER = None
_TRANSLATOR = None


def load_whisper(size: str = "small"):
    """Lazy-load Whisper model (use 'tiny'/'base'/'small' for speed)."""
    global _WHISPER
    if _WHISPER is None:
        _WHISPER = whisper.load_model(size)
    return _WHISPER


def load_summarizer():
    """Lightweight summarizer (DistilBART CNN)."""
    global _SUMMARIZER
    if _SUMMARIZER is None:
        _SUMMARIZER = hf_pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    return _SUMMARIZER


def get_translator():
    """googletrans translator (free, best-effort)."""
    global _TRANSLATOR
    if _TRANSLATOR is None:
        _TRANSLATOR = Translator()
    return _TRANSLATOR


# ---------------------------
# Video helpers (title, thumbnail)
# ---------------------------
def get_video_info(url: str) -> Dict[str, Any]:
    """
    Return {'title': str, 'thumbnail': str or None, 'uploader': str or None, 'duration': int seconds or None}
    """
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return {
        "title": info.get("title"),
        "thumbnail": info.get("thumbnail"),
        "uploader": info.get("uploader"),
        "duration": info.get("duration"),
    }


# ---------------------------
# Download audio to MP3 (avoids WebM issues)
# ---------------------------
def download_youtube_audio(
    url: str,
    output_dir: str = "downloads",
    ffmpeg_location: Optional[str] = None
) -> str:
    """
    Downloads best audio and extracts to MP3 using ffmpeg via yt_dlp.
    Returns the mp3 file path.
    """
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Sanitize filename pattern
    outtmpl = os.path.join(output_dir, "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
    }

    # If user has ffmpeg in a custom path
    if ffmpeg_location:
        ydl_opts["ffmpeg_location"] = ffmpeg_location
    elif os.getenv("FFMPEG_PATH"):
        ydl_opts["ffmpeg_location"] = os.getenv("FFMPEG_PATH")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # After post-processing, file should be .mp3
        video_id = info.get("id")
        mp3_path = os.path.join(output_dir, f"{video_id}.mp3")
        if not os.path.exists(mp3_path):
            # fallback: search for mp3 in folder
            for f in os.listdir(output_dir):
                if f.startswith(video_id) and f.lower().endswith(".mp3"):
                    mp3_path = os.path.join(output_dir, f)
                    break
        if not os.path.exists(mp3_path):
            raise RuntimeError("Audio download failed: MP3 not found.")
        return mp3_path


# ---------------------------
# Transcription
# ---------------------------
def transcribe_audio(
    audio_path: str,
    whisper_size: str = "small"
) -> Tuple[str, str]:
    """
    Transcribe audio file with Whisper.
    Returns (text, detected_lang_code).
    """
    model = load_whisper(whisper_size)
    result = model.transcribe(audio_path)
    text = (result.get("text") or "").strip()
    lang = result.get("language") or "unknown"
    return text, lang


# ---------------------------
# Chunking utilities
# ---------------------------
def split_into_chunks(text: str, max_chars: int = 3500) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    words = text.split()
    chunks, cur, cur_len = [], [], 0
    for w in words:
        wlen = len(w) + 1
        if cur_len + wlen > max_chars and cur:
            chunks.append(" ".join(cur))
            cur, cur_len = [w], wlen
        else:
            cur.append(w)
            cur_len += wlen
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ---------------------------
# Translation (googletrans)
# ---------------------------
def translate_text(text: str, target_lang: str) -> str:
    """
    Translate long text to target_lang using googletrans (best-effort).
    """
    if not text.strip():
        return ""
    translator = get_translator()
    chunks = split_into_chunks(text, max_chars=4500)
    out_chunks = []
    for ch in chunks:
        res = translator.translate(ch, dest=target_lang)
        out_chunks.append(res.text)
    return "\n".join(out_chunks).strip()


# ---------------------------
# Summarization
# ---------------------------
def summarize_text_english(text: str, max_len: int = 150, min_len: int = 40) -> str:
    """
    Summarize long text (expects English input) using DistilBART CNN.
    """
    if not text.strip():
        return ""
    summarizer = load_summarizer()

    # Summarize chunk-by-chunk then summarize the concatenation for a clean final summary
    chunks = split_into_chunks(text, max_chars=1500)
    partials = []
    for ch in chunks:
        try:
            out = summarizer(ch, max_length=max_len, min_length=min_len, do_sample=False)
            partials.append(out[0]["summary_text"])
        except Exception:
            partials.append(ch[:300] + ("..." if len(ch) > 300 else ""))

    if not partials:
        return ""

    combined = " ".join(partials)
    try:
        final = summarizer(combined, max_length=max_len, min_length=min_len, do_sample=False)
        return final[0]["summary_text"]
    except Exception:
        return combined[:400] + ("..." if len(combined) > 400 else "")


# ---------------------------
# Convenience helpers
# ---------------------------
POPULAR_LANGS: Dict[str, str] = {
    "English": "English",
    "Tamil": "Tamil",
    "Hindi": "Hindi",
    "French": "French",
    "German": "German",
    "Spanish": "Spanish",
    "Chinese (Simplified)": "Chinese",
    "Japanese": "Japanese",
    "Korean": "Korean",
    "Russian": "Russian",
    "Arabic": "Arabic",
    "Portuguese": "Portuguese",
    "Italian": "Italian",
}

def save_text_file(content: str, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content or "")
