"""Dựng video từ ảnh tĩnh (slideshow) và thêm nhạc nền. Không dùng AI tạo hình."""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import image_tools as it
from .ffmpeg_tools import ENCODE, _run, probe

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(paths: list[str | Path]) -> list[Path]:
    """Nhận danh sách file hoặc thư mục; thư mục được sắp xếp theo tên."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        elif p.suffix.lower() in IMAGE_EXT and p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"Không phải ảnh hoặc thư mục: {p}")
    if not out:
        raise ValueError("Không tìm thấy ảnh nào")
    return out


def slideshow_duration(count: int, seconds: float, fade: float) -> float:
    return seconds if count == 1 else count * seconds + fade


def make_slideshow(images: list[str | Path], out: str | Path, *, aspect: str = "16:9", seconds: float = 3.0,
                   fade: float = 0.5, fit: str = "blur", title: str | None = None,
                   music: str | Path | None = None, music_volume: float = 0.6, fps: int = 30) -> Path:
    """Ghép ảnh thành video, chuyển cảnh mờ dần; có thể thêm thẻ tiêu đề đầu và nhạc nền."""
    if seconds <= fade * 1.5:
        raise ValueError("Mỗi ảnh phải dài hơn 1,5 lần thời gian chuyển cảnh")
    paths = collect_images(images)
    with tempfile.TemporaryDirectory() as tmp:
        frames: list[Path] = []
        if title:
            frames.append(it.save_image(it.title_card(title, aspect), Path(tmp) / "f000.jpg"))
        for i, p in enumerate(paths, 1):
            frames.append(it.save_image(it.fit_to_aspect(it.open_image(p), aspect, fit), Path(tmp) / f"f{i:03d}.jpg"))
        n = len(frames)
        total = slideshow_duration(n, seconds, fade)
        cmd = ["ffmpeg", "-y"]
        for f in frames:
            cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{seconds + fade:.3f}", "-i", str(f)]
        if music:
            cmd += ["-stream_loop", "-1", "-i", str(music)]
        parts = [f"[{i}:v]format=yuv420p,setsar=1,fps={fps}[v{i}]" for i in range(n)]
        last = "v0"
        for k in range(1, n):
            parts.append(f"[{last}][v{k}]xfade=transition=fade:duration={fade}:offset={k * seconds:.3f}[x{k}]")
            last = f"x{k}"
        script = Path(tmp) / "graph.txt"
        script.write_text(";\n".join(parts), encoding="utf-8")
        cmd += ["-filter_complex_script", str(script), "-map", f"[{last}]"]
        if music:
            cmd += ["-map", f"{n}:a",
                    "-af", f"volume={music_volume},afade=t=out:st={max(0.0, total - 1.5):.3f}:d=1.5"]
        _run(cmd + ["-t", f"{total:.3f}"] + ENCODE + [str(out)])
    return Path(out)


def add_music(video: str | Path, music: str | Path, out: str | Path, volume: float = 0.25) -> Path:
    """Thêm nhạc nền (lặp lại cho đủ độ dài, giảm dần ở cuối). Giữ tiếng gốc nếu có."""
    info = probe(video)
    dur = info["duration"]
    fade = f"afade=t=out:st={max(0.0, dur - 1.5):.3f}:d=1.5"
    cmd = ["ffmpeg", "-y", "-i", str(video), "-stream_loop", "-1", "-i", str(music)]
    if info["has_audio"]:
        graph = (f"[1:a]volume={volume},{fade}[m];[0:a][m]amix=inputs=2:duration=first:"
                 "dropout_transition=0[a]")
    else:
        graph = f"[1:a]volume={volume},{fade}[a]"
    _run(cmd + ["-filter_complex", graph, "-map", "0:v", "-map", "[a]", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "160k", "-t", f"{dur:.3f}", str(out)])
    return Path(out)
