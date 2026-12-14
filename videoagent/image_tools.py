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


STICKERS = {"tear": "giọt nước mắt", "cry_laugh": "mặt cười chảy nước mắt", "heart": "trái tim", "star": "ngôi sao"}
STICKER_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")
LABEL_DEFAULT = "Ảnh chỉnh sửa vui"


def _tear(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float) -> None:
    """Giọt nước: đỉnh nhọn ở trên, thân tròn ở dưới."""
    d.polygon([(cx, cy - r * 1.6), (cx - r * 0.9, cy + r * 0.1), (cx + r * 0.9, cy + r * 0.1)], fill=(70, 160, 245))
    d.ellipse([cx - r, cy - r * 0.45, cx + r, cy + r * 1.55], fill=(70, 160, 245), outline=(30, 100, 190), width=max(2, int(r * 0.12)))
    d.ellipse([cx - r * 0.5, cy + r * 0.1, cx - r * 0.1, cy + r * 0.6], fill=(190, 225, 255))


def sticker(kind: str, size: int = 256) -> Image.Image:
    """Vẽ sticker hoạt hình (có nền trong suốt). Rõ ràng là đồ trang trí, không phải ảnh thật."""
    import math
    if kind not in STICKERS:
        raise ValueError(f"Sticker không hỗ trợ: {kind}. Chọn: {', '.join(STICKERS)}")
    s = 512
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if kind == "tear":
        _tear(d, s * 0.5, s * 0.5, s * 0.3)
    elif kind == "cry_laugh":
        d.ellipse([s * 0.08, s * 0.08, s * 0.92, s * 0.92], fill=(255, 204, 51), outline=(200, 140, 20), width=14)
        for ex in (0.34, 0.66):
            d.arc([s * (ex - 0.11), s * 0.30, s * (ex + 0.11), s * 0.48], 200, 340, fill=(90, 50, 10), width=18)
        d.pieslice([s * 0.28, s * 0.46, s * 0.72, s * 0.84], 0, 180, fill=(130, 40, 40))
        d.pieslice([s * 0.36, s * 0.66, s * 0.64, s * 0.84], 0, 180, fill=(235, 110, 110))
        for tx in (0.17, 0.83):
            _tear(d, s * tx, s * 0.5, s * 0.07)
    elif kind == "heart":
        d.ellipse([s * 0.1, s * 0.15, s * 0.55, s * 0.6], fill=(230, 40, 70))
        d.ellipse([s * 0.45, s * 0.15, s * 0.9, s * 0.6], fill=(230, 40, 70))
        d.polygon([(s * 0.12, s * 0.45), (s * 0.88, s * 0.45), (s * 0.5, s * 0.9)], fill=(230, 40, 70))
    else:
        pts = []
        for i in range(10):
            r = s * (0.42 if i % 2 == 0 else 0.18)
            a = -math.pi / 2 + i * math.pi / 5
            pts.append((s * 0.5 + r * math.cos(a), s * 0.52 + r * math.sin(a)))
        d.polygon(pts, fill=(255, 205, 40), outline=(210, 150, 20))
    return im.resize((size, size), Image.LANCZOS)


def _corner(img: Image.Image, w: int, h: int, position: str, margin_ratio: float = 0.03) -> tuple[int, int]:
    if position not in STICKER_POSITIONS:
        raise ValueError(f"Vị trí không hỗ trợ: {position}. Chọn: {', '.join(STICKER_POSITIONS)}")
    m = int(min(img.size) * margin_ratio)
    x = m if position.endswith("left") else img.width - w - m
    y = m if position.startswith("top") else img.height - h - m
    return x, y


def add_sticker(img: Image.Image, kind: str, position: str = "top-right", size_ratio: float = 0.16) -> Image.Image:
    """Dán sticker vào góc ảnh. Chỉ cho phép ở 4 góc, không dán lên giữa ảnh để không che mặt người."""
    size = max(32, int(min(img.size) * size_ratio))
    st = sticker(kind, size)
    out = img.convert("RGBA")
    out.alpha_composite(st, _corner(img, size, size, position))
    return out.convert("RGB")


def meme_frame(img: Image.Image, top: str | None = None, bottom: str | None = None) -> Image.Image:
    """Thêm dải trắng chứa chữ ở trên và/hoặc dưới ảnh (kiểu meme), chữ nằm ngoài khuôn mặt."""
    font = load_font(max(14, int(min(img.size) * 0.065)))
    probe_draw = ImageDraw.Draw(img)

    def bar(text: str | None) -> tuple[int, list[str]]:
        if not text:
            return 0, []
        lines = _wrap(probe_draw, text, font, int(img.width * 0.92))
        return int(font.size * 1.3) * len(lines) + int(font.size * 0.7), lines

    top_h, top_lines = bar(top)
    bot_h, bot_lines = bar(bottom)
    canvas = Image.new("RGB", (img.width, img.height + top_h + bot_h), "white")
    canvas.paste(img, (0, top_h))
    d = ImageDraw.Draw(canvas)
    for lines, y0 in ((top_lines, int(font.size * 0.35)), (bot_lines, top_h + img.height + int(font.size * 0.35))):
        y = y0
        for line in lines:
            d.text(((canvas.width - d.textlength(line, font=font)) / 2, y), line, font=font, fill="black")
            y += int(font.size * 1.3)
    return canvas


def add_label(img: Image.Image, text: str = LABEL_DEFAULT, position: str = "bottom-left") -> Image.Image:
    """Gắn nhãn nhỏ ở góc, báo ảnh đã được chỉnh sửa."""
    font = load_font(max(12, int(min(img.size) * 0.03)))
    out = img.convert("RGBA")
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    pad = int(font.size * 0.5)
    w = int(d.textlength(text, font=font)) + 2 * pad
    h = int(font.size * 1.2) + 2 * pad
    x, y = _corner(out, w, h, position, 0.02)
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=(0, 0, 0, 150))
    d.text((x + pad, y + pad), text, font=font, fill=(255, 255, 255, 255))
    return Image.alpha_composite(out, layer).convert("RGB")


def save_image(img: Image.Image, out: str | Path) -> Path:
    out = Path(out)
    if out.suffix.lower() in (".jpg", ".jpeg"):
        img.save(out, quality=92, optimize=True)
    else:
        img.save(out)
    return out


def edit_image(src: str | Path, out: str | Path, *, aspect: str | None = None, fit: str = "cover",
               auto: bool = False, brightness: float = 1.0, contrast: float = 1.0, color: float = 1.0,
               sharpness: float = 1.0, text: str | None = None, text_pos: str = "bottom",
               stickers: list[str] | None = None, sticker_pos: str = "top-right",
               meme_top: str | None = None, meme_bottom: str | None = None,
               label: str | None = None, label_pos: str = "bottom-left") -> Path:
    img = open_image(src)
    if aspect:
        img = fit_to_aspect(img, aspect, fit)
    img = enhance(img, auto=auto, brightness=brightness, contrast=contrast, color=color, sharpness=sharpness)
    if text:
        img = add_text(img, text, text_pos)
    for i, kind in enumerate(stickers or []):
        # nhiều sticker: xếp lần lượt sang các góc kế tiếp, bắt đầu từ sticker_pos
        start = STICKER_POSITIONS.index(sticker_pos) if sticker_pos in STICKER_POSITIONS else 1
        img = add_sticker(img, kind, STICKER_POSITIONS[(start + i) % 4])
    if meme_top or meme_bottom:
        img = meme_frame(img, meme_top, meme_bottom)
    if label:
        img = add_label(img, label, label_pos)
    return save_image(img, out)
