"""Quy trình tự động: cắt lặng → (chọn highlight) → đổi khung → phụ đề → chuẩn hóa âm lượng."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from . import ffmpeg_tools as ff
from .highlights import heuristic_highlights, llm_highlights
from .transcribe import shift_segments, transcribe, write_srt


def log_action(out_dir: Path, action: str, source: str, result: str) -> None:
    """Nhật ký thao tác: thời gian, việc, nguồn, kết quả."""
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%d/%m/%Y %H:%M:%S"), "action": action, "source": source, "result": result}
    with (out_dir / "agent-log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _finish(src: Path, segs: list[dict], final: Path, work: Path, *, aspect: str | None,
            captions: bool, normalize: bool, name: str) -> Path:
    cur = src
    if aspect:
        nxt = work / f"{name}.reframe.mp4"
        ff.reframe(cur, nxt, aspect)
        cur = nxt
    if captions and segs:
        srt = write_srt(segs, final.with_suffix(".srt"))
        nxt = work / f"{name}.sub.mp4"
        ff.burn_subtitles(cur, srt, nxt)
        cur = nxt
    if normalize:
        ff.normalize_audio(cur, final)
    else:
        shutil.copyfile(cur, final)
    return final


def auto_edit(src: str | Path, out_dir: str | Path, *, aspect: str | None = None, captions: bool = False,
              cut_silence: bool = True, normalize: bool = True, clips: int = 0,
              clip_len: tuple[float, float] = (20, 60), llm: bool = False,
              whisper_model: str = "small", language: str | None = None) -> list[Path]:
    src, out_dir = Path(src).resolve(), Path(out_dir).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    work.mkdir(exist_ok=True)
    stem = src.stem
    try:
        cur = src
        if cut_silence:
            cur, stats = ff.cut_silence(src, work / f"{stem}.cut.mp4")
            log_action(out_dir, "cắt đoạn lặng", src.name, json.dumps(stats))

        segs: list[dict] = []
        if captions or clips:
            segs = transcribe(cur, whisper_model, language)
            log_action(out_dir, "phiên âm", cur.name, f"{len(segs)} đoạn")

        results: list[Path] = []
        if clips:
            pick = llm_highlights if llm else heuristic_highlights
            for i, h in enumerate(pick(segs, clips, *clip_len), 1):
                name = f"{stem}.clip{i}"
                clip = ff.extract_clip(cur, h["start"], h["end"], work / f"{name}.raw.mp4")
                final = out_dir / f"{name}.final.mp4"
                _finish(clip, shift_segments(segs, h["start"], h["end"]), final, work,
                        aspect=aspect, captions=captions, normalize=normalize, name=name)
                log_action(out_dir, f"xuất clip {i}", src.name,
                           f"{h['start']:.1f}-{h['end']:.1f}s {h.get('title', '')}".strip())
                results.append(final)
        else:
            final = out_dir / f"{stem}.final.mp4"
            _finish(cur, segs, final, work, aspect=aspect, captions=captions,
                    normalize=normalize, name=stem)
            log_action(out_dir, "xuất bản dựng", src.name, final.name)
            results.append(final)
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)
