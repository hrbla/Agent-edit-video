# Agent edit video

Agent edit video dùng FFmpeg để dựng, faster-whisper để phiên âm và Claude để hiểu lệnh, lập kế hoạch và chọn đoạn hay. Làm theo mô hình của OpusClip, CapCut, Descript và Submagic ở mức bản đầu (MVP).



## Cài đặt
```bash
sudo apt install ffmpeg          # hoặc brew install ffmpeg
pip install -r requirements.txt  # anthropic, faster-whisper, Pillow, pytest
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
| Ảnh | Đổi khung 16:9, 9:16, 1:1, 4:5 (cắt giữa, viền đen hoặc nền mờ), tự cân bằng, chỉnh sáng/tương phản/màu/độ nét, chèn chữ, ghép ảnh lưới | Có |
| Ảnh vui | Sticker hoạt hình (giọt nước mắt, mặt cười khóc, tim, sao) dán ở 4 góc, dải chữ kiểu meme trên/dưới ảnh, nhãn "Ảnh chỉnh sửa vui" | Có |
| Vật thể trong ảnh | Tách người/vật khỏi nền (PNG trong suốt), thay nền màu/ảnh/làm mờ, thu/phóng đều một vật thể, xóa vật thể và vá nền | Có (cần cài thêm) |
| Video từ ảnh | Slideshow chuyển cảnh mờ dần, thẻ tiêu đề, nhạc nền; thêm nhạc vào video có sẵn | Có |
| Điều khiển | Không ghi đè file gốc, chỉ ghi vào thư mục đầu ra, nhật ký `agent-log.jsonl` | Có |
| Chưa làm | Bám theo chủ thể khi đổi khung, tách nền ảnh, khử ồn, che mặt, brand kit, dịch phụ đề, xuất EDL/XML, tạo ảnh/video bằng AI (Veo, Kling, Runway...) | Hướng phát triển |

## Ảnh, slideshow và nhạc

```bash
python -m videoagent image anh.jpg --aspect 1:1 --fit blur --auto --brightness 1.1 --text "Chào mừng" --out outputs/anh.jpg
python -m videoagent image anh.jpg --sticker cry_laugh --sticker tear --meme-bottom "Cười chảy cả nước mắt" --label --out outputs/anh-vui.jpg
python -m videoagent collage a.jpg b.jpg c.jpg --cols 2 --out outputs/ghep.jpg
python -m videoagent slideshow ./thu-muc-anh --aspect 9:16 --seconds 3 --title "Album BLA" --music nhac.mp3 --out outputs/show.mp4
python -m videoagent music video.mp4 nhac.mp3 --volume 0.25 --out outputs/video-co-nhac.mp4
```

Các công cụ này chỉ cắt, chỉnh sáng màu, chèn chữ, dán sticker ở góc ảnh và ghép. Sticker và chữ meme là đồ trang trí rõ ràng, nằm ngoài khuôn mặt. Agent không tạo ảnh hay video bằng AI và không thay đổi nét mặt hay cảm xúc của người trong ảnh. Khi đăng ảnh chỉnh vui có người thật, nên dùng `--label` và xin phép người trong ảnh. Nhạc và ảnh ngoài cần được kiểm tra bản quyền trước khi đăng.

## Vật thể trong ảnh (cần cài thêm)

```bash
pip install -r requirements-objects.txt   # OpenCV, rembg, onnxruntime; lần đầu tự tải mô hình 4-176 MB
python -m videoagent cutout anh.jpg --out outputs/tach.png --model u2net_human_seg
python -m videoagent background anh.jpg --out outputs/nen-mo.jpg --blur 25      # hoặc --color "#58a0de" / --bg-image nen.jpg
python -m videoagent resize-object anh.jpg --out outputs/thu.jpg --box 1280,1180,330,230 --scale 0.6
python -m videoagent remove-object anh.jpg --out outputs/xoa.jpg --box 0,1000,460,340 --box-only
```

- `--box x,y,rộng,cao` (pixel) khoanh vùng chứa vật thể. Bắt buộc với `remove-object`, để không xóa nhầm.
- `--model`: `u2net_human_seg` cho người; `u2net` hoặc `isnet-general-use` cho vật; `u2netp` nhẹ nhưng kém chính xác.
- `resize-object` chỉ thu/phóng ĐỀU (0.25 đến 3.0), không bóp méo hình dạng.
- Vá nền bằng OpenCV khá tốt với nền đơn giản; nền nhiều chi tiết (bàn gỗ, hàng rào) sẽ bị nhòe, nên khoanh vùng nhỏ.
- Không dùng để đổi nét mặt, biểu cảm hay hoán đổi khuôn mặt. Chỉ xử lý ảnh bạn có quyền chỉnh sửa.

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
  image_tools.py   # đổi khung, chỉnh ảnh, chèn chữ, ghép ảnh (Pillow)
  video_tools.py   # slideshow từ ảnh, thêm nhạc nền
  object_tools.py  # tách nền, thay nền, thu/phóng đều, xóa vật thể (OpenCV + rembg)
  cli.py           # probe | auto | image | collage | slideshow | music | chat
```
Model mặc định là `claude-sonnet-5-5`, đổi bằng biến môi trường `VIDEOAGENT_MODEL`.
