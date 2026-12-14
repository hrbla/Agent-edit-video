from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import ffmpeg_tools as ff
from . import image_tools as it
from . import object_tools as ot
from . import video_tools as vt
from .agent import Workspace, run_agent
from .pipeline import auto_edit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="videoagent", description="Agent edit video")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="Xem thông tin video")
    p.add_argument("video")

    a = sub.add_parser("auto", help="Chạy quy trình tự động, không cần API")
    a.add_argument("video")
    a.add_argument("--out", default="outputs")
    a.add_argument("--aspect", choices=list(ff.ASPECTS))
    a.add_argument("--captions", action="store_true", help="Phiên âm và ghi phụ đề (cần faster-whisper)")
    a.add_argument("--no-cut-silence", action="store_true")
    a.add_argument("--no-normalize", action="store_true")
    a.add_argument("--clips", type=int, default=0, help="Tách N clip highlight (cần faster-whisper)")
    a.add_argument("--clip-len", default="20-60", help="Độ dài clip, giây, vd 20-60")
    a.add_argument("--llm", action="store_true", help="Dùng Claude chọn highlight (cần ANTHROPIC_API_KEY)")
    a.add_argument("--whisper-model", default="small")
    a.add_argument("--language")

    im = sub.add_parser("image", help="Chỉnh ảnh: đổi khung, tăng chất lượng, chèn chữ")
    im.add_argument("image")
    im.add_argument("--out", default="outputs/anh-da-sua.jpg")
    im.add_argument("--aspect", choices=list(ff.ASPECTS))
    im.add_argument("--fit", choices=list(it.FIT_MODES), default="cover")
    im.add_argument("--auto", action="store_true", help="Tự cân bằng tương phản")
    im.add_argument("--brightness", type=float, default=1.0)
    im.add_argument("--contrast", type=float, default=1.0)
    im.add_argument("--color", type=float, default=1.0)
    im.add_argument("--sharpness", type=float, default=1.0)
    im.add_argument("--text")
    im.add_argument("--text-pos", choices=["top", "center", "bottom"], default="bottom")
    im.add_argument("--sticker", action="append", choices=list(it.STICKERS),
                    help="Dán sticker hoạt hình vào góc ảnh; dùng nhiều lần để dán nhiều sticker")
    im.add_argument("--sticker-pos", choices=list(it.STICKER_POSITIONS), default="top-right")
    im.add_argument("--meme-top", help="Chữ ở dải trắng phía trên ảnh")
    im.add_argument("--meme-bottom", help="Chữ ở dải trắng phía dưới ảnh")
    im.add_argument("--label", nargs="?", const=it.LABEL_DEFAULT,
                    help=f"Gắn nhãn ở góc ảnh (mặc định: {it.LABEL_DEFAULT})")
    im.add_argument("--label-pos", choices=list(it.STICKER_POSITIONS), default="bottom-left")

    co = sub.add_parser("collage", help="Ghép nhiều ảnh thành một ảnh lưới")
    co.add_argument("images", nargs="+")
    co.add_argument("--out", default="outputs/ghep-anh.jpg")
    co.add_argument("--cols", type=int, default=2)

    sl = sub.add_parser("slideshow", help="Dựng video từ ảnh (file hoặc thư mục), có tiêu đề và nhạc")
    sl.add_argument("images", nargs="+")
    sl.add_argument("--out", default="outputs/slideshow.mp4")
    sl.add_argument("--aspect", choices=list(ff.ASPECTS), default="16:9")
    sl.add_argument("--seconds", type=float, default=3.0, help="Giây mỗi ảnh")
    sl.add_argument("--fade", type=float, default=0.5, help="Giây chuyển cảnh")
    sl.add_argument("--fit", choices=list(it.FIT_MODES), default="blur")
    sl.add_argument("--title", help="Thẻ tiêu đề ở đầu video")
    sl.add_argument("--music", help="File nhạc nền")

    def obj_args(sp, box_required=False):
        sp.add_argument("image")
        sp.add_argument("--out", required=True)
        sp.add_argument("--model", choices=list(ot.MODELS), default=ot.DEFAULT_MODEL)
        sp.add_argument("--box", required=box_required, help="Khung chọn x,y,rộng,cao (pixel)")

    cu = sub.add_parser("cutout", help="Tách người/vật thể khỏi nền, lưu PNG trong suốt")
    obj_args(cu)
    bgp = sub.add_parser("background", help="Thay nền: --color, --bg-image hoặc --blur")
    obj_args(bgp)
    bgp.add_argument("--color")
    bgp.add_argument("--bg-image")
    bgp.add_argument("--blur", type=float)
    rz = sub.add_parser("resize-object", help="Thu/phóng đều một vật thể và vá nền chỗ cũ")
    obj_args(rz)
    rz.add_argument("--scale", type=float, required=True, help="0.25 đến 3.0")
    rz.add_argument("--anchor", choices=list(ot.ANCHORS), default="bottom")
    rm = sub.add_parser("remove-object", help="Xóa vật thể trong khung rồi vá nền")
    obj_args(rm, box_required=True)
    rm.add_argument("--box-only", action="store_true", help="Xóa cả hình chữ nhật, không dùng mô hình tách nền")

    mu = sub.add_parser("music", help="Thêm nhạc nền vào video")
    mu.add_argument("video")
    mu.add_argument("music")
    mu.add_argument("--out", default="outputs/video-co-nhac.mp4")
    mu.add_argument("--volume", type=float, default=0.25)

    c = sub.add_parser("chat", help="Trò chuyện với agent (Claude) để edit")
    c.add_argument("input_dir")
    c.add_argument("--out", default="outputs")
    c.add_argument("--whisper-model", default="small")
    c.add_argument("--no-llm-highlights", action="store_true")

    args = ap.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 2


def _run(args) -> int:
    if args.cmd == "probe":
        print(json.dumps(ff.probe(args.video), indent=2))
        return 0
    if args.cmd == "auto":
        lo, _, hi = args.clip_len.partition("-")
        outs = auto_edit(args.video, args.out, aspect=args.aspect, captions=args.captions,
                         cut_silence=not args.no_cut_silence, normalize=not args.no_normalize,
                         clips=args.clips, clip_len=(float(lo), float(hi or lo)), llm=args.llm,
                         whisper_model=args.whisper_model, language=args.language)
        print("Đã xuất:\n" + "\n".join(f"  {p}" for p in outs))
        return 0
    if args.cmd in {"cutout", "background", "resize-object", "remove-object"}:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        if args.cmd == "cutout":
            out = ot.cutout(args.image, args.out, model=args.model, box=args.box)
        elif args.cmd == "background":
            out = ot.replace_background(args.image, args.out, color=args.color, image=args.bg_image,
                                        blur=args.blur, model=args.model, box=args.box)
        elif args.cmd == "resize-object":
            out = ot.resize_object(args.image, args.out, args.scale, box=args.box, anchor=args.anchor, model=args.model)
        else:
            out = ot.remove_object(args.image, args.out, box=args.box, model=args.model, use_box_as_mask=args.box_only)
        print(f"Đã xuất: {out}")
        return 0
    if args.cmd in {"image", "collage", "slideshow", "music"}:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        if args.cmd == "image":
            out = it.edit_image(args.image, args.out, aspect=args.aspect, fit=args.fit, auto=args.auto,
                                brightness=args.brightness, contrast=args.contrast, color=args.color,
                                sharpness=args.sharpness, text=args.text, text_pos=args.text_pos,
                                stickers=args.sticker, sticker_pos=args.sticker_pos,
                                meme_top=args.meme_top, meme_bottom=args.meme_bottom,
                                label=args.label, label_pos=args.label_pos)
        elif args.cmd == "collage":
            out = it.save_image(it.collage(args.images, args.cols), args.out)
        elif args.cmd == "slideshow":
            out = vt.make_slideshow(args.images, args.out, aspect=args.aspect, seconds=args.seconds,
                                    fade=args.fade, fit=args.fit, title=args.title, music=args.music)
        else:
            out = vt.add_music(args.video, args.music, args.out, args.volume)
        print(f"Đã xuất: {out}")
        return 0
    ws = Workspace(args.input_dir, args.out, args.whisper_model, llm=not args.no_llm_highlights)
    print("Agent edit video. Gõ yêu cầu, Enter để gửi; 'thoát' để dừng.")
    history: list = []
    while True:
        try:
            msg = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if msg.lower() in {"thoát", "exit", "quit"}:
            return 0
        if msg:
            run_agent(ws, msg, history)


if __name__ == "__main__":
    sys.exit(main())
