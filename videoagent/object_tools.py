"""Công cụ xử lý vật thể trong ảnh: tách nền, thu/phóng đều, xóa và vá nền.

Cần cài thêm: pip install -r requirements-objects.txt (OpenCV, rembg, onnxruntime).
Chỉ thu/phóng ĐỀU tỷ lệ (không bóp méo hình dạng). Không đổi nét mặt hay biểu cảm của người.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageColor, ImageFilter, ImageOps

MODELS = ("u2net_human_seg", "u2net", "u2netp", "isnet-general-use")
DEFAULT_MODEL = "u2net_human_seg"
ANCHORS = ("bottom", "center", "top")
SCALE_RANGE = (0.25, 3.0)
_SESSIONS: dict = {}

Box = tuple[int, int, int, int]  # x, y, rộng, cao


def _need_cv():
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise RuntimeError("Cần cài OpenCV: pip install -r requirements-objects.txt") from e
    return cv2, np


def parse_box(text: str | Box | None) -> Box | None:
    """'x,y,rộng,cao' hoặc (x, y, rộng, cao) -> tuple số nguyên."""
    if text is None:
        return None
    parts = [int(float(p)) for p in (text.split(",") if isinstance(text, str) else text)]
    if len(parts) != 4:
        raise ValueError("Khung chọn phải gồm 4 số: x,y,rộng,cao")
    return tuple(parts)  # type: ignore[return-value]


def _check_box(box: Box, size: tuple[int, int]) -> Box:
    x, y, w, h = box
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > size[0] or y + h > size[1]:
        raise ValueError(f"Khung chọn {box} nằm ngoài ảnh {size[0]}x{size[1]} hoặc có kích thước không hợp lệ")
    return box


def open_rgb(path: str | Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def get_mask(img: Image.Image, model: str = DEFAULT_MODEL, box: Box | None = None):
    """Mặt nạ vật thể (numpy uint8 0-255) bằng rembg. Có `box` thì chỉ tách trong khung đó."""
    cv2, np = _need_cv()
    if model not in MODELS:
        raise ValueError(f"Mô hình không hỗ trợ: {model}. Chọn: {', '.join(MODELS)}")
    try:
        from rembg import new_session, remove
    except ImportError as e:
        raise RuntimeError("Cần cài rembg: pip install -r requirements-objects.txt") from e
    if model not in _SESSIONS:
        _SESSIONS[model] = new_session(model)
    full = np.zeros((img.height, img.width), np.uint8)
    if box:
        x, y, w, h = _check_box(box, img.size)
        crop = remove(img.crop((x, y, x + w, y + h)), session=_SESSIONS[model], only_mask=True)
        full[y:y + h, x:x + w] = np.array(crop)
    else:
        full[:] = np.array(remove(img, session=_SESSIONS[model], only_mask=True))
    return full


def _soft(mask):
    cv2, np = _need_cv()
    m = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (0, 0), 1.5)
    return m


def _resolve_mask(img: Image.Image, mask, model: str, box: Box | None):
    cv2, np = _need_cv()
    m = mask if mask is not None else get_mask(img, model, box)
    if m.shape != (img.height, img.width):
        raise ValueError("Mặt nạ phải cùng kích thước với ảnh")
    if cv2.countNonZero((m > 128).astype(np.uint8)) == 0:
        raise ValueError("Không tìm thấy vật thể để xử lý (mặt nạ trống); thử đổi khung chọn hoặc mô hình")
    return m


def cutout(src: str | Path, out: str | Path, *, model: str = DEFAULT_MODEL, box: Box | None = None,
           mask=None) -> Path:
    """Tách vật thể/người khỏi nền, lưu PNG nền trong suốt."""
    img = open_rgb(src)
    m = _soft(_resolve_mask(img, mask, model, parse_box(box)))
    rgba = img.convert("RGBA")
    rgba.putalpha(Image.fromarray(m))
    out = Path(out).with_suffix(".png")
    rgba.save(out)
    return out


def replace_background(src: str | Path, out: str | Path, *, color: str | None = None,
                       image: str | Path | None = None, blur: float | None = None,
                       model: str = DEFAULT_MODEL, box: Box | None = None, mask=None) -> Path:
    """Giữ vật thể/người, thay nền: màu trơn, ảnh khác, hoặc làm mờ nền gốc."""
    if sum(x is not None for x in (color, image, blur)) != 1:
        raise ValueError("Chọn đúng một trong: color, image, blur")
    img = open_rgb(src)
    m = _soft(_resolve_mask(img, mask, model, parse_box(box)))
    if color is not None:
        bg = Image.new("RGB", img.size, ImageColor.getrgb(color))
    elif image is not None:
        bg = ImageOps.fit(open_rgb(image), img.size, Image.LANCZOS)
    else:
        bg = img.filter(ImageFilter.GaussianBlur(blur))
    bg = bg.convert("RGBA")
    fg = img.convert("RGBA")
    fg.putalpha(Image.fromarray(m))
    bg.alpha_composite(fg)
    out = Path(out)
    bg.convert("RGB").save(out, quality=92) if out.suffix.lower() in (".jpg", ".jpeg") else bg.save(out)
    return out


def _inpaint(bgr, mask, grow: int = 15):
    cv2, np = _need_cv()
    grown = cv2.dilate((mask > 128).astype(np.uint8) * 255, np.ones((grow, grow), np.uint8))
    return cv2.inpaint(bgr, grown, 5, cv2.INPAINT_TELEA)


def remove_object(src: str | Path, out: str | Path, *, box: Box | None = None, model: str = DEFAULT_MODEL,
                  mask=None, use_box_as_mask: bool = False) -> Path:
    """Xóa vật thể rồi vá nền. Nên chỉ rõ `box` quanh vật thể cần xóa.
    use_box_as_mask: xóa cả hình chữ nhật (không cần mô hình tách nền)."""
    cv2, np = _need_cv()
    img = open_rgb(src)
    box = parse_box(box)
    if use_box_as_mask:
        if box is None:
            raise ValueError("use_box_as_mask cần có box")
        x, y, w, h = _check_box(box, img.size)
        mask = np.zeros((img.height, img.width), np.uint8)
        mask[y:y + h, x:x + w] = 255
    elif mask is None and box is None:
        raise ValueError("Cần chỉ khung chọn (box) quanh vật thể cần xóa, để không xóa nhầm")
    m = _resolve_mask(img, mask, model, box)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    res = _inpaint(bgr, m)
    out = Path(out)
    Image.fromarray(cv2.cvtColor(res, cv2.COLOR_BGR2RGB)).save(out, **({"quality": 92} if out.suffix.lower() in (".jpg", ".jpeg") else {}))
    return out


def resize_object(src: str | Path, out: str | Path, scale: float, *, box: Box | None = None,
                  anchor: str = "bottom", model: str = DEFAULT_MODEL, mask=None) -> Path:
    """Thu/phóng ĐỀU một vật thể (giữ nguyên tỷ lệ), vá nền chỗ cũ, đặt lại theo neo.
    anchor: bottom (đáy giữ nguyên), center, top."""
    cv2, np = _need_cv()
    lo, hi = SCALE_RANGE
    if not lo <= scale <= hi:
        raise ValueError(f"scale phải trong khoảng {lo}-{hi}")
    if anchor not in ANCHORS:
        raise ValueError(f"anchor không hợp lệ: {anchor}. Chọn: {', '.join(ANCHORS)}")
    img = open_rgb(src)
    m = _resolve_mask(img, mask, model, parse_box(box))
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    canvas = _inpaint(bgr, m)
    x, y, w, h = cv2.boundingRect((m > 128).astype(np.uint8))
    soft = _soft(m)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    obj = cv2.resize(bgr[y:y + h, x:x + w], (nw, nh), interpolation=interp)
    alpha = cv2.resize(soft[y:y + h, x:x + w], (nw, nh), interpolation=interp).astype(np.float32) / 255
    ox = x + (w - nw) // 2
    oy = {"bottom": y + h - nh, "center": y + (h - nh) // 2, "top": y}[anchor]
    x0, y0 = max(ox, 0), max(oy, 0)
    x1, y1 = min(ox + nw, canvas.shape[1]), min(oy + nh, canvas.shape[0])
    if x1 > x0 and y1 > y0:
        o = obj[y0 - oy:y1 - oy, x0 - ox:x1 - ox].astype(np.float32)
        a = alpha[y0 - oy:y1 - oy, x0 - ox:x1 - ox, None]
        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        canvas[y0:y1, x0:x1] = (o * a + roi * (1 - a)).astype(np.uint8)
    out = Path(out)
    Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(out, **({"quality": 92} if out.suffix.lower() in (".jpg", ".jpeg") else {}))
    return out
