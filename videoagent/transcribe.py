"""Phiên âm (faster-whisper, cài thêm khi cần) và ghi file phụ đề SRT."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

Segment = dict  # {"start": float, "end": float, "text": str}


def transcribe(path: str | Path, model: str = "small", language: str | None = None) -> list[Segment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError("Cần cài faster-whisper để phiên âm: pip install faster-whisper") from e
    m = WhisperModel(model, compute_type="int8")
    segs, _ = m.transcribe(str(path), language=language, vad_filter=True)
    return [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segs if s.text.strip()]


def _ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(segments: list[Segment], path: str | Path, width: int = 32) -> Path:
    lines = []
    for i, s in enumerate(segments, 1):
        text = "\n".join(textwrap.wrap(s["text"], width=width)[:2]) or s["text"]
        lines += [str(i), f"{_ts(s['start'])} --> {_ts(s['end'])}", text, ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


def shift_segments(segments: list[Segment], start: float, end: float) -> list[Segment]:
    """Lấy các đoạn nằm trong [start, end] và dời mốc về 0 (dùng sau khi cắt clip)."""
    out = []
    for s in segments:
        if s["end"] <= start or s["start"] >= end:
            continue
        out.append({"start": round(max(s["start"], start) - start, 2),
                    "end": round(min(s["end"], end) - start, 2), "text": s["text"]})
    return out


def save_segments(segments: list[Segment], path: str | Path) -> Path:
    Path(path).write_text(json.dumps(segments, ensure_ascii=False, indent=1), encoding="utf-8")
    return Path(path)


def load_segments(path: str | Path) -> list[Segment]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
