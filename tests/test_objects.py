import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from videoagent import object_tools as ot
from videoagent.agent import Workspace, dispatch
from videoagent.cli import main

RED = np.array([220, 40, 40])


def red_pixels(path):
    a = np.array(Image.open(path).convert("RGB")).astype(int)
    return (np.abs(a - RED).sum(axis=2) < 60)


@pytest.fixture()
def ball(tmp_path):
    """Ảnh 400x300 nền chuyển màu, quả bóng đỏ tâm (200,150) bán kính 60."""
    img = np.zeros((300, 400, 3), np.uint8)
    for x in range(400):
        img[:, x] = (60 + x // 4, 150, 200 - x // 5)
    cv2.circle(img, (200, 150), 60, (int(RED[2]), int(RED[1]), int(RED[0])), -1)  # BGR
    path = tmp_path / "ball.png"
    cv2.imwrite(str(path), img)
    mask = np.zeros((300, 400), np.uint8)
    cv2.circle(mask, (200, 150), 60, 255, -1)
    return path, mask


def test_parse_box():
    assert ot.parse_box("10, 20,30,40") == (10, 20, 30, 40)
    assert ot.parse_box(None) is None
    with pytest.raises(ValueError):
        ot.parse_box("1,2,3")


def test_cutout_alpha_follows_mask(ball, tmp_path):
    path, mask = ball
    out = ot.cutout(path, tmp_path / "cut.jpg", mask=mask)   # đuôi .jpg bị ép thành .png
    assert out.suffix == ".png"
    rgba = np.array(Image.open(out))
    assert rgba.shape[2] == 4 and rgba[150, 200, 3] == 255 and rgba[5, 5, 3] == 0


def test_replace_background_color_and_blur(ball, tmp_path):
    path, mask = ball
    out = ot.replace_background(path, tmp_path / "c.png", color="#00ff00", mask=mask)
    px = Image.open(out).convert("RGB")
    assert px.getpixel((5, 5)) == (0, 255, 0) and px.getpixel((200, 150))[0] > 180
    out = ot.replace_background(path, tmp_path / "b.png", blur=20, mask=mask)
    assert Image.open(out).size == (400, 300)
    with pytest.raises(ValueError):
        ot.replace_background(path, tmp_path / "x.png", mask=mask)
    with pytest.raises(ValueError):
        ot.replace_background(path, tmp_path / "x.png", color="red", blur=5, mask=mask)


def test_resize_object_shrinks_and_keeps_bottom(ball, tmp_path):
    path, mask = ball
    before = red_pixels(path)
    out = ot.resize_object(path, tmp_path / "s.png", 0.5, mask=mask, anchor="bottom")
    after = red_pixels(out)
    assert 0.15 < after.sum() / before.sum() < 0.35                   # diện tích ~ 0.5^2
    assert abs(np.where(after.any(axis=1))[0].max() - np.where(before.any(axis=1))[0].max()) <= 3
    assert not after[95:110, 195:205].any()                           # chỗ cũ ở đỉnh bóng đã được vá nền
    assert Image.open(out).size == (400, 300)


def test_resize_object_grow_center_and_edge_clipping(ball, tmp_path):
    path, mask = ball
    out = ot.resize_object(path, tmp_path / "g.png", 3.0, mask=mask, anchor="center")
    assert red_pixels(out).sum() > red_pixels(path).sum() * 3
    assert Image.open(out).size == (400, 300)


def test_resize_rejects_bad_arguments(ball, tmp_path):
    path, mask = ball
    for scale in (0.1, 5):
        with pytest.raises(ValueError):
            ot.resize_object(path, tmp_path / "x.png", scale, mask=mask)
    with pytest.raises(ValueError):
        ot.resize_object(path, tmp_path / "x.png", 1.0, mask=mask, anchor="left")
    with pytest.raises(ValueError):
        ot.resize_object(path, tmp_path / "x.png", 1.0, mask=np.zeros((300, 400), np.uint8))
    with pytest.raises(ValueError):
        ot.resize_object(path, tmp_path / "x.png", 1.0, mask=np.zeros((10, 10), np.uint8))


def test_remove_object_box_only_fills_and_leaves_rest(ball, tmp_path):
    path, _ = ball
    src = np.array(Image.open(path).convert("RGB"))
    out = ot.remove_object(path, tmp_path / "r.png", box=(130, 80, 140, 140), use_box_as_mask=True)
    res = np.array(Image.open(out).convert("RGB"))
    assert not red_pixels(out).any()
    assert (res[:, :100] == src[:, :100]).all() and (res[:, 300:] == src[:, 300:]).all()


def test_remove_object_requires_box_and_valid_box(ball, tmp_path):
    path, _ = ball
    with pytest.raises(ValueError):
        ot.remove_object(path, tmp_path / "x.png")
    with pytest.raises(ValueError):
        ot.remove_object(path, tmp_path / "x.png", box=(350, 250, 100, 100), use_box_as_mask=True)
    with pytest.raises(ValueError):
        ot.remove_object(path, tmp_path / "x.png", use_box_as_mask=True)


def test_agent_remove_object_via_dispatch_and_cli(ball, tmp_path):
    path, _ = ball
    ws = Workspace(path.parent, tmp_path / "out")
    r = dispatch(ws, "remove_object", {"image": "ball.png", "output": "da-xoa", "box": [130, 80, 140, 140],
                                       "use_box_as_mask": True})
    assert r["output"] == "da-xoa.jpg" and (tmp_path / "out" / "da-xoa.jpg").exists()
    with pytest.raises(KeyError):
        dispatch(ws, "remove_object", {"image": "ball.png", "output": "x"})      # thiếu box
    assert main(["remove-object", str(path), "--out", str(tmp_path / "cli.png"),
                 "--box", "130,80,140,140", "--box-only"]) == 0
    assert not red_pixels(tmp_path / "cli.png").any()


@pytest.fixture(scope="module")
def rembg_ready():
    pytest.importorskip("rembg")
    try:
        ot.get_mask(Image.new("RGB", (64, 64), "white"), "u2netp")
    except Exception as e:  # không tải được mô hình (mạng) thì bỏ qua
        pytest.skip(f"Không dùng được mô hình rembg: {e}")


def test_rembg_end_to_end_on_ball(ball, tmp_path, rembg_ready):
    path, _ = ball
    out = ot.cutout(path, tmp_path / "auto.png", model="u2netp")
    alpha = np.array(Image.open(out))[..., 3]
    assert alpha[150, 200] > 200 and alpha[5, 5] < 50
    ws = Workspace(path.parent, tmp_path / "out")
    r = dispatch(ws, "resize_object", {"image": "ball.png", "output": "nho", "scale": 0.6, "model": "u2netp"})
    assert (tmp_path / "out" / r["output"]).exists()
