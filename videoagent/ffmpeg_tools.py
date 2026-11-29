"""Các thao tác FFmpeg cơ bản. Không bao giờ sửa file gốc: luôn ghi ra file mới."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

ASPECTS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}

ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "160k"]


class FFmpegError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise FFmpegError(f"{cmd[0]} lỗi:\n{p.stderr[-1500:]}")
    return p


def probe(path: str | Path) -> dict:
    p = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
              "-show_streams", str(path)])
    info = json.loads(p.stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise FFmpegError("File không có luồng video")
    num, _, den = video.get("r_frame_rate", "25/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 25.0
    return {
        "duration": round(float(info["format"]["duration"]), 3),
        "width": video["width"],
        "height": video["height"],
        "fps": round(fps, 2),
        "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
    }


def detect_silence(path: str | Path, noise_db: float = -35.0, min_dur: float = 0.5) -> list[tuple[float, float]]:
    info = probe(path)
    if not info["has_audio"]:
        return []
    p = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
              "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"])
    out: list[tuple[float, float]] = []
    start = None
    for line in p.stderr.splitlines():
        m = re.search(r"silence_start: (-?[\d.]+)", line)
        if m:
            start = max(0.0, float(m.group(1)))
            continue
        m = re.search(r"silence_end: ([\d.]+)", line)
        if m and start is not None:
            out.append((start, float(m.group(1))))
            start = None
    if start is not None:
        out.append((start, info["duration"]))
    return out


def keep_segments(duration: float, silences: list[tuple[float, float]],
                  pad: float = 0.1, min_keep: float = 0.3) -> list[tuple[float, float]]:
    """Đảo các đoạn lặng thành các đoạn giữ lại, chừa `pad` giây hai đầu cho tự nhiên."""
    segs: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in sorted(silences):
        end = min(duration, s + pad)
        if end - cursor >= min_keep:
            segs.append((cursor, end))
        cursor = max(cursor, e - pad)
    if duration - cursor >= min_keep:
        segs.append((cursor, duration))
    return segs


def cut_segments(src: str | Path, segments: list[tuple[float, float]], out: str | Path) -> Path:
    if not segments:
        raise FFmpegError("Không có đoạn nào để giữ lại")
    audio = probe(src)["has_audio"]
    parts, labels = [], []
    for i, (a, b) in enumerate(segments):
        parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
        if audio:
            parts.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{i}]")
            labels.append(f"[a{i}]")
    parts.append("".join(labels) + f"concat=n={len(segments)}:v=1:a={1 if audio else 0}[v]"
                 + ("[a]" if audio else ""))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(";\n".join(parts))
        script = f.name
    try:
        cmd = ["ffmpeg", "-y", "-i", str(src), "-filter_complex_script", script, "-map", "[v]"]
        if audio:
            cmd += ["-map", "[a]"]
        _run(cmd + ENCODE + [str(out)])
    finally:
        Path(script).unlink(missing_ok=True)
    return Path(out)


def cut_silence(src: str | Path, out: str | Path, noise_db: float = -35.0,
                min_dur: float = 0.5) -> tuple[Path, dict]:
    info = probe(src)
    silences = detect_silence(src, noise_db, min_dur)
    segs = keep_segments(info["duration"], silences)
    if not silences or not segs:
        return Path(src), {"removed_seconds": 0.0, "silences": 0}
    cut_segments(src, segs, out)
    kept = sum(b - a for a, b in segs)
    return Path(out), {"removed_seconds": round(info["duration"] - kept, 2), "silences": len(silences)}


def extract_clip(src: str | Path, start: float, end: float, out: str | Path) -> Path:
    _run(["ffmpeg", "-y", "-i", str(src), "-ss", f"{start:.3f}", "-to", f"{end:.3f}"]
         + ENCODE + [str(out)])
    return Path(out)


def reframe(src: str | Path, out: str | Path, aspect: str) -> Path:
    """Cắt giữa khung theo tỷ lệ đích rồi scale. (Chưa bám theo chủ thể.)"""
    if aspect not in ASPECTS:
        raise ValueError(f"Tỷ lệ không hỗ trợ: {aspect}. Chọn: {', '.join(ASPECTS)}")
    w, h = ASPECTS[aspect]
    ar = w / h
    vf = f"crop=w='min(iw,ih*{ar:.5f})':h='min(ih,iw/{ar:.5f})',scale={w}:{h},setsar=1"
    _run(["ffmpeg", "-y", "-i", str(src), "-vf", vf] + ENCODE + [str(out)])
    return Path(out)


def _esc_filter_path(p: str | Path) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def burn_subtitles(src: str | Path, srt: str | Path, out: str | Path, font_size: int = 14) -> Path:
    style = f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,Outline=2,Alignment=2,MarginV=40"
    vf = f"subtitles='{_esc_filter_path(srt)}':force_style='{style}'"
    _run(["ffmpeg", "-y", "-i", str(src), "-vf", vf] + ENCODE + [str(out)])
    return Path(out)


def normalize_audio(src: str | Path, out: str | Path) -> Path:
    if not probe(src)["has_audio"]:
        _run(["ffmpeg", "-y", "-i", str(src), "-c", "copy", str(out)])
        return Path(out)
    _run(["ffmpeg", "-y", "-i", str(src), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
          "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", str(out)])
    return Path(out)
