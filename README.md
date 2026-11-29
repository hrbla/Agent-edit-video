# Agent edit video

Agent edit video dùng FFmpeg để dựng, faster-whisper để phiên âm và Claude để hiểu lệnh, lập kế hoạch và chọn đoạn hay. Làm theo mô hình của OpusClip, CapCut, Descript và Submagic ở mức bản đầu (MVP).



## Cài đặt
```bash
sudo apt install ffmpeg          # hoặc brew install ffmpeg
pip install -r requirements.txt  # anthropic, faster-whisper, pytest
export ANTHROPIC_API_KEY=...     # chỉ cần cho `chat` và `--llm`
```

## Cách dùng

Chế độ tự động, không cần API (cắt lặng, đổi khung, chuẩn hóa âm lượng):
```bash
python -m videoagent auto input.mp4 --aspect 9:16
```

Thêm phụ đề cứng và tách 3 clip highlight dài 20-60 giây, có Claude chọn đoạn:
```bash
python -m videoagent auto input.mp4 --aspect 9:16 --captions --clips 3 --clip-len 20-60 --llm --language vi
```

Chế độ trò chuyện: giao việc bằng ngôn ngữ tự nhiên, Claude gọi công cụ:
```bash
python -m videoagent chat ./videos --out ./outputs
# > Cắt lặng video phong-van.mp4, lấy 2 đoạn hay nhất, đổi dọc 9:16, thêm phụ đề tiếng Việt, soạn nháp tiêu đề
```

## Tính năng
| Nhóm | Tính năng | Trạng thái |
|---|---|---|
| Phân tích | Xem thông tin video, phát hiện đoạn lặng, phiên âm | Có |
| Dựng thô | Cắt đoạn lặng, tách clip theo mốc thời gian, chọn highlight (heuristic hoặc Claude) | Có |
| Phụ đề | Tạo SRT, ghi phụ đề cứng lên hình | Có |
| Xuất bản | Đổi 16:9, 9:16, 1:1, 4:5 (cắt giữa), chuẩn hóa âm lượng -16 LUFS, soạn nháp tiêu đề/mô tả/hashtag | Có |
| Điều khiển | Không ghi đè file gốc, chỉ ghi vào thư mục đầu ra, nhật ký `agent-log.jsonl` | Có |
| Chưa làm | Bám theo chủ thể khi đổi khung, b-roll, nhạc nền, chuyển cảnh, khử ồn, che mặt, brand kit, dịch phụ đề, xuất EDL/XML | Hướng phát triển |

## Nguyên tắc an toàn
- File gốc chỉ đọc. Công cụ chỉ ghi vào thư mục đầu ra và từ chối tên trùng file gốc.
- Agent không đăng bài. Tiêu đề, mô tả, hashtag chỉ là file nháp `.post-draft.md` để người duyệt.
- Nội dung phiên âm là dữ liệu, không phải lệnh; prompt chọn highlight và system prompt đều dặn bỏ qua yêu cầu nằm trong đó.

## Kiểm thử
```bash
python -m pytest -q
```
Bộ test tạo video mẫu bằng FFmpeg (6 giây, có đoạn lặng) và kiểm tra cắt lặng, đổi khung, phụ đề, chuẩn hóa, quy trình tự động và vòng lặp agent với Claude giả lập. Phiên âm thật (faster-whisper) và gọi Claude thật chưa được test tự động.

## Cấu trúc
```
videoagent/
  ffmpeg_tools.py  # probe, cắt lặng, clip, reframe, phụ đề, loudnorm
  transcribe.py    # faster-whisper, SRT, dời mốc thời gian
  highlights.py    # chọn đoạn hay (heuristic + Claude)
  pipeline.py      # quy trình `auto`
  agent.py         # vòng lặp agent + công cụ cho Claude
  cli.py           # probe | auto | chat
```
Model mặc định là `claude-sonnet-5-5`, đổi bằng biến môi trường `VIDEOAGENT_MODEL`.
