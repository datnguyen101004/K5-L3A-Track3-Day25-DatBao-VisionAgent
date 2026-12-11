# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** DatBao (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/datnguyen101004/K5-L3A-Track3-Day25-DatBao-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

Nhóm 2 người (ngoại lệ so với quy định 3–4 người — TODO: xác nhận với coach). Bốn vai trò được chia cho 2 người như bảng dưới.

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Phạm Nguyễn Tất Đạt | TODO | Infra & Sweep Lead + Data & Probe Lead | Host endpoint Colab; `probe.py` (`convert_with`, `infer_convention`), `submission/converter.py`, `DEFENDED_SYSTEM_PROMPT`; 7 ảnh probe/sweep/main + gold; chạy probe → sweep → main → overlays; report mục 2, 3, 4, 7; bonus B3, BA, BB, BE, BF |
| 2 | Ngô Gia Bảo | 2A202603482 | Core Pipeline Lead + Stress Test & QA Lead | `geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `pipeline.py` (`enforce_consistency`), `overlay.py`, `sweep.py` (`find_sweet_spot`); 6 ảnh abstention/injection + gold; chạy stress; report mục 0, 1, 5, 6, 8; bonus B1, B4, BC, BD |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## NgoGiaBao-2A202603482

- Vai trò: Core Pipeline Lead + Stress Test & QA Lead.
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py`: `iou`, `box_errors`, `prediction_errors`, `wilson_ci` (issue #2).
  - `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`), `src/lab25/sweep.py` (`find_sweet_spot`) (issue #4).
  - 6 ảnh `submission/images/abstention/` và `submission/images/injection/` + gold trong `gold.jsonl`; chạy `run_lab.py stress` (issue #6).
  - Bonus `src/lab25/bonus.py`: `evidence_aligned` (B1), `risk_coverage` (B4), `routing_table` (BC), `cohen_kappa` (BD); `bonus/bonus_gold.jsonl` (note box cho B1) (issue #9).
- Điều đã hiểu được: TODO (tự viết — ví dụ: vì sao phải ép nhất quán abstain/box trước khi chấm, vì sao Wilson CI với N=3 rất rộng, khác biệt giữa detection rate và EAD).
- Khó khăn và cách xử lý: TODO (tự viết).

## TODO-PhamNguyenTatDat-MSSV

- Vai trò: Infra & Sweep Lead + Data & Probe Lead.
- Phần đã làm (file / commit): TODO (Đạt tự điền).
- Điều đã hiểu được: TODO (Đạt tự điền).
- Khó khăn và cách xử lý: TODO (Đạt tự điền).
