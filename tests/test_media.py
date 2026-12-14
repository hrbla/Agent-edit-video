import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from videoagent import ffmpeg_tools as ff
from videoagent import image_tools as it
from videoagent import video_tools as vt
from videoagent.agent import Workspace, dispatch


@pytest.fixture()
def photos(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    for name, size, color in [("a.jpg", (800, 600), (200, 40, 40)), ("b.png", (600, 900), (40, 160, 60)),
                              ("c.jpg", (1000, 1000), (40, 60, 200))]:
        Image.new("RGB", size, color).save(d / name)
    return d


@pytest.fixture()
def music(tmp_path):
    p = tmp_path / "in" / "nhac.mp3"
    p.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=330:d=2", str(p)], check=True, capture_output=True)
    return p


@pytest.mark.parametrize("mode", it.FIT_MODES)
def test_fit_to_aspect_sizes(photos, mode):
    img = it.fit_to_aspect(it.open_image(photos / "b.png"), "9:16", mode)
    assert img.size == (1080, 1920)


def test_fit_rejects_bad_args(photos):
    img = it.open_image(photos / "a.jpg")
    with pytest.raises(ValueError):
        it.fit_to_aspect(img, "3:2")
    with pytest.raises(ValueError):
        it.fit_to_aspect(img, "1:1", "stretch")


def test_enhance_changes_brightness_only_when_asked(photos):
    img = it.open_image(photos / "a.jpg")
    assert it.enhance(img).getpixel((5, 5)) == img.getpixel((5, 5))
    assert sum(it.enhance(img, brightness=1.3).getpixel((5, 5))) > sum(img.getpixel((5, 5)))


def test_add_text_draws_pixels_and_keeps_original(photos):
    img = it.open_image(photos / "a.jpg")
    out = it.add_text(img, "Xin chào các bạn, đây là một dòng chữ khá dài để thử xuống dòng", "bottom")
    assert out.size == img.size and out.tobytes() != img.tobytes()
    assert img.getpixel((400, 570)) == (200, 40, 40)


def test_edit_image_and_collage(photos, tmp_path):
    out = it.edit_image(photos / "a.jpg", tmp_path / "o.jpg", aspect="1:1", auto=True, text="Tiêu đề")
    assert Image.open(out).size == (1080, 1080)
    sheet = it.collage([photos / "a.jpg", photos / "b.png", photos / "c.jpg"], cols=2)
    assert sheet.size[0] > sheet.size[1] * 0.9


def test_slideshow_duration_matches_formula(photos, music, tmp_path):
    out = vt.make_slideshow([photos], tmp_path / "s.mp4", aspect="9:16", seconds=2, fade=0.5, title="Album")
    info = ff.probe(out)
    assert (info["width"], info["height"]) == (1080, 1920)
    assert abs(info["duration"] - vt.slideshow_duration(4, 2, 0.5)) < 0.3
    assert not info["has_audio"]


def test_slideshow_with_music_and_single_image(photos, music, tmp_path):
    out = vt.make_slideshow([photos / "a.jpg"], tmp_path / "one.mp4", seconds=2, music=music)
    info = ff.probe(out)
    assert info["has_audio"] and abs(info["duration"] - 2) < 0.3


def test_slideshow_rejects_short_images_and_empty(photos, tmp_path):
    with pytest.raises(ValueError):
        vt.make_slideshow([photos], tmp_path / "x.mp4", seconds=0.5, fade=0.5)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        vt.collect_images([empty])


def test_add_music_to_silent_and_voiced_video(photos, music, tmp_path):
    silent = vt.make_slideshow([photos / "a.jpg"], tmp_path / "silent.mp4", seconds=2)
    a = vt.add_music(silent, music, tmp_path / "a.mp4")
    assert ff.probe(a)["has_audio"] and abs(ff.probe(a)["duration"] - ff.probe(silent)["duration"]) < 0.3
    b = vt.add_music(a, music, tmp_path / "b.mp4", volume=0.1)
    assert ff.probe(b)["has_audio"]


def test_agent_tools_via_dispatch(photos, music, tmp_path):
    ws = Workspace(photos.parent / "in", tmp_path / "out")
    r = dispatch(ws, "edit_image", {"image": "a.jpg", "output": "x", "aspect": "1:1", "text": "Hi"})
    assert r["output"] == "x.jpg" and (tmp_path / "out" / "x.jpg").exists()
    r = dispatch(ws, "make_slideshow", {"images": ["a.jpg", "b.png"], "output": "show", "seconds": 2,
                                        "music": "nhac.mp3", "title": "Demo"})
    assert r["has_audio"] and (tmp_path / "out" / "show.mp4").exists()
    r = dispatch(ws, "add_music", {"video": "show.mp4", "music": "nhac.mp3", "output": "show2"})
    assert r["output"] == "show2.mp4"
    with pytest.raises(ValueError):
        dispatch(ws, "edit_image", {"image": "a.jpg", "output": "a.jpg"})
    with pytest.raises(FileNotFoundError):
        dispatch(ws, "make_slideshow", {"images": ["../etc/passwd"], "output": "bad"})


@pytest.mark.parametrize("kind", list(it.STICKERS))
def test_stickers_are_transparent_cartoons(kind):
    st = it.sticker(kind, 128)
    assert st.mode == "RGBA" and st.size == (128, 128)
    assert st.getpixel((0, 0))[3] == 0
    assert any(st.getpixel((x, y))[3] > 200 for x in range(0, 128, 8) for y in range(0, 128, 8))


def test_sticker_only_in_corners_and_never_centre(photos):
    img = it.open_image(photos / "a.jpg")
    out = it.add_sticker(img, "cry_laugh", "top-right")
    cx, cy = img.width // 2, img.height // 2
    assert out.getpixel((cx, cy)) == img.getpixel((cx, cy))
    assert out.tobytes() != img.tobytes()
    with pytest.raises(ValueError):
        it.add_sticker(img, "cry_laugh", "center")
    with pytest.raises(ValueError):
        it.sticker("khong-co")


def test_meme_frame_adds_bars_and_keeps_photo(photos):
    img = it.open_image(photos / "a.jpg")
    out = it.meme_frame(img, "Trên", "Dưới dòng chữ rất dài để thử xuống dòng trong dải trắng của ảnh")
    assert out.width == img.width and out.height > img.height
    assert out.getpixel((2, 2)) == (255, 255, 255)
    assert it.meme_frame(img).size == img.size


def test_label_marks_corner(photos):
    img = it.open_image(photos / "c.jpg")
    out = it.add_label(img, position="bottom-left")
    assert out.size == img.size and out.getpixel((40, img.height - 40)) != img.getpixel((40, img.height - 40))


def test_edit_image_combines_sticker_meme_label_and_never_alters_face_area(photos, tmp_path):
    out = it.edit_image(photos / "c.jpg", tmp_path / "vui.jpg", stickers=["tear", "star"],
                        meme_bottom="Cười chảy cả nước mắt", label=it.LABEL_DEFAULT)
    res = Image.open(out)
    src = it.open_image(photos / "c.jpg")
    assert res.height > src.height
    assert abs(res.getpixel((500, 500))[0] - src.getpixel((500, 500))[0]) < 8  # giữa ảnh không bị đụng tới


def test_agent_edit_image_with_stickers_via_dispatch(photos, tmp_path):
    ws = Workspace(photos, tmp_path / "out")
    r = dispatch(ws, "edit_image", {"image": "a.jpg", "output": "vui", "stickers": ["cry_laugh"],
                                    "meme_top": "Khóc vì cười", "label": "Ảnh chỉnh sửa vui"})
    assert r["output"] == "vui.jpg" and (tmp_path / "out" / "vui.jpg").exists()
    with pytest.raises(ValueError):
        dispatch(ws, "edit_image", {"image": "a.jpg", "output": "bad", "stickers": ["ma-quai"]})
