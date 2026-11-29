from __future__ import annotations

import argparse
import json
import sys

from . import ffmpeg_tools as ff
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

    c = sub.add_parser("chat", help="Trò chuyện với agent (Claude) để edit")
    c.add_argument("input_dir")
    c.add_argument("--out", default="outputs")
    c.add_argument("--whisper-model", default="small")
    c.add_argument("--no-llm-highlights", action="store_true")

    args = ap.parse_args(argv)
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
