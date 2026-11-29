import subprocess
from types import SimpleNamespace

import pytest

from videoagent import ffmpeg_tools as ff
from videoagent.agent import Workspace, dispatch, run_agent
from videoagent.highlights import heuristic_highlights
from videoagent.pipeline import auto_edit
from videoagent.transcribe import shift_segments, write_srt


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """6 giây: tiếng 0-2s, lặng 2-4s, tiếng 4-6s."""
    p = tmp_path_factory.mktemp("in") / "sample.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=d=6:s=640x360:r=25",
         "-f", "lavfi", "-i", "aevalsrc=0.5*sin(440*2*PI*t)*(lt(t\\,2)+gt(t\\,4)):d=6:s=44100",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)],
        check=True, capture_output=True)
    return p


def test_keep_segments_inverts_silence():
    segs = ff.keep_segments(10.0, [(2.0, 4.0)], pad=0.1)
    assert segs == [(0.0, 2.1), (3.9, 10.0)]


def test_keep_segments_drops_tiny_pieces_and_handles_leading_silence():
    assert ff.keep_segments(5.0, [(0.0, 1.0)], pad=0.1) == [(0.9, 5.0)]
    assert ff.keep_segments(5.0, [(0.0, 5.0)]) == []


def test_detect_and_cut_silence(sample, tmp_path):
    sil = ff.detect_silence(sample)
    assert len(sil) == 1 and 1.8 < sil[0][0] < 2.3 and 3.7 < sil[0][1] < 4.3
    out, stats = ff.cut_silence(sample, tmp_path / "cut.mp4")
    assert stats["removed_seconds"] > 1.3
    assert 3.8 < ff.probe(out)["duration"] < 4.6


def test_reframe_vertical(sample, tmp_path):
    out = ff.reframe(sample, tmp_path / "v.mp4", "9:16")
    info = ff.probe(out)
    assert (info["width"], info["height"]) == (1080, 1920)


def test_burn_subtitles_and_normalize(sample, tmp_path):
    srt = write_srt([{"start": 0.0, "end": 2.0, "text": "Xin chào các bạn"}], tmp_path / "a.srt")
    sub = ff.burn_subtitles(sample, srt, tmp_path / "sub.mp4")
    norm = ff.normalize_audio(sub, tmp_path / "norm.mp4")
    assert ff.probe(norm)["has_audio"]


def test_shift_segments_and_srt(tmp_path):
    segs = [{"start": 5, "end": 8, "text": "a"}, {"start": 9, "end": 12, "text": "b"}]
    assert shift_segments(segs, 6, 10) == [{"start": 0.0, "end": 2.0, "text": "a"},
                                           {"start": 3.0, "end": 4.0, "text": "b"}]
    text = write_srt(segs, tmp_path / "x.srt").read_text(encoding="utf-8")
    assert "00:00:05,000 --> 00:00:08,000" in text


def test_heuristic_highlights_non_overlapping():
    segs = [{"start": i * 5.0, "end": i * 5.0 + 4.5, "text": "một câu nói khá dài ở đây."} for i in range(20)]
    h = heuristic_highlights(segs, n=2, min_len=20, max_len=30)
    assert len(h) == 2 and h[0]["end"] <= h[1]["start"]
    assert all(20 <= x["end"] - x["start"] <= 30 for x in h)


def test_auto_edit_end_to_end_without_whisper(sample, tmp_path):
    outs = auto_edit(sample, tmp_path / "out", aspect="1:1")
    info = ff.probe(outs[0])
    assert (info["width"], info["height"]) == (1080, 1080)
    assert info["duration"] < 5
    assert (tmp_path / "out" / "agent-log.jsonl").exists()
    assert not (tmp_path / "out" / "_work").exists()
    assert sample.exists()


def test_workspace_never_overwrites_or_escapes(sample, tmp_path):
    ws = Workspace(sample.parent, tmp_path / "out")
    with pytest.raises(ValueError):
        ws.dst("sample.mp4")
    with pytest.raises(FileNotFoundError):
        ws.src("../../etc/passwd")
    assert ws.dst("../../evil").parent == ws.out_dir


def test_agent_loop_with_fake_claude(sample, tmp_path):
    ws = Workspace(sample.parent, tmp_path / "out")

    def block(**kw):
        return SimpleNamespace(**kw)

    script = [
        SimpleNamespace(stop_reason="tool_use", content=[
            block(type="text", text="Cắt đoạn lặng."),
            block(type="tool_use", id="t1", name="cut_silence",
                  input={"video": "sample.mp4", "output": "cut"})]),
        SimpleNamespace(stop_reason="end_turn", content=[block(type="text", text="Xong: cut.mp4")]),
    ]
    calls = []

    class Fake:
        class messages:
            @staticmethod
            def create(**kw):
                calls.append(kw)
                return script[len(calls) - 1]

    said = []
    msgs = run_agent(ws, "cắt lặng", client=Fake, on_text=said.append)
    assert (tmp_path / "out" / "cut.mp4").exists()
    assert said == ["Cắt đoạn lặng.", "Xong: cut.mp4"]
    assert msgs[-2]["content"][0]["is_error"] is False
    assert dispatch(ws, "list_files", {})["output"].count("cut.mp4") == 1
