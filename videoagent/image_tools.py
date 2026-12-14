"""Chỉnh ảnh cơ bản bằng Pillow: đổi khung, tăng chất lượng, chèn chữ, ghép ảnh.

Không dùng AI tạo hình và không thay đổi nét mặt hay nội dung ảnh.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from .ffmpeg_tools import ASPECTS

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FIT_MODES = ("cover", "contain", "blur")


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def open_image(path: str | Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def fit_to_aspect(img: Image.Image, aspect: str, mode: str = "cover") -> Image.Image:
    """cover: cắt giữa cho đầy khung; contain: giữ nguyên ảnh, viền đen;
    blur: giữ nguyên ảnh, nền là chính ảnh đó làm mờ."""
    if aspect not in ASPECTS:
        raise ValueError(f"Tỷ lệ không hỗ trợ: {aspect}. Chọn: {', '.join(ASPECTS)}")
    if mode not in FIT_MODES:
        raise ValueError(f"Kiểu khung không hỗ trợ: {mode}. Chọn: {', '.join(FIT_MODES)}")
    size = ASPECTS[aspect]
    if mode == "cover":
        return ImageOps.fit(img, size, Image.LANCZOS)
    if mode == "contain":
        return ImageOps.pad(img, size, Image.LANCZOS, color=(0, 0, 0))
    bg = ImageOps.fit(img, size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(40))
    bg = ImageEnhance.Brightness(bg).enhance(0.6)
    fg = ImageOps.contain(img, size, Image.LANCZOS)
    bg.paste(fg, ((size[0] - fg.width) // 2, (size[1] - fg.height) // 2))
    return bg


def enhance(img: Image.Image, *, auto: bool = False, brightness: float = 1.0, contrast: float = 1.0,
            color: float = 1.0, sharpness: float = 1.0) -> Image.Image:
    """Hệ số 1.0 là giữ nguyên; >1 tăng, <1 giảm."""
    if auto:
        img = ImageOps.autocontrast(img, cutoff=1)
    for cls, factor in ((ImageEnhance.Brightness, brightness), (ImageEnhance.Contrast, contrast),
                        (ImageEnhance.Color, color), (ImageEnhance.Sharpness, sharpness)):
        if factor != 1.0:
            img = cls(img).enhance(factor)
    return img


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if cur and draw.textlength(trial, font=font) > max_width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


def add_text(img: Image.Image, text: str, position: str = "bottom", size_ratio: float = 0.06) -> Image.Image:
    """Chèn chữ trắng viền đen. position: top | center | bottom."""
    if position not in ("top", "center", "bottom"):
        raise ValueError("position phải là top, center hoặc bottom")
    img = img.copy()
    draw = ImageDraw.Draw(img)
    font = load_font(max(12, int(min(img.size) * size_ratio)))
    lines = _wrap(draw, text, font, int(img.width * 0.88))
    line_h = int(font.size * 1.25)
    total = line_h * len(lines)
    margin = int(img.height * 0.06)
    y = {"top": margin, "center": (img.height - total) // 2, "bottom": img.height - total - margin}[position]
    for line in lines:
        w = draw.textlength(line, font=font)
        draw.text(((img.width - w) / 2, y), line, font=font, fill="white",
                  stroke_width=max(2, font.size // 12), stroke_fill="black")
        y += line_h
    return img


def title_card(text: str, aspect: str = "16:9", bg: tuple[int, int, int] = (20, 24, 38)) -> Image.Image:
    img = Image.new("RGB", ASPECTS[aspect], bg)
    return add_text(img, text, "center", 0.09)


def collage(paths: list[str | Path], cols: int = 2, cell: tuple[int, int] = (800, 800),
            gap: int = 12, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    if not paths:
        raise ValueError("Cần ít nhất một ảnh")
    cols = max(1, min(cols, len(paths)))
    rows = -(-len(paths) // cols)
    sheet = Image.new("RGB", (cols * cell[0] + (cols + 1) * gap, rows * cell[1] + (rows + 1) * gap), bg)
    for i, p in enumerate(paths):
        tile = ImageOps.fit(open_image(p), cell, Image.LANCZOS)
        sheet.paste(tile, (gap + (i % cols) * (cell[0] + gap), gap + (i // cols) * (cell[1] + gap)))
    return sheet


def save_image(img: Image.Image, out: str | Path) -> Path:
    out = Path(out)
    if out.suffix.lower() in (".jpg", ".jpeg"):
        img.save(out, quality=92, optimize=True)
    else:
        img.save(out)
    return out


def edit_image(src: str | Path, out: str | Path, *, aspect: str | None = None, fit: str = "cover",
               auto: bool = False, brightness: float = 1.0, contrast: float = 1.0, color: float = 1.0,
               sharpness: float = 1.0, text: str | None = None, text_pos: str = "bottom") -> Path:
    img = open_image(src)
    if aspect:
        img = fit_to_aspect(img, aspect, fit)
    img = enhance(img, auto=auto, brightness=brightness, contrast=contrast, color=color, sharpness=sharpness)
    if text:
        img = add_text(img, text, text_pos)
    return save_image(img, out)
