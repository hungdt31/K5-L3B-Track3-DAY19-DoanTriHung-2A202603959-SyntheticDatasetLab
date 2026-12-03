# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `DoanTriHung` (Bài cá nhân — 1 thành viên)
- Lớp: `L3B`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): `https://github.com/hungdt31/K5-L3B-Track3-DAY19-DoanTriHung-2A202603959-SyntheticDatasetLab`
- Task chọn: Xếp lịch hội thảo có ràng buộc (`ScheduleEnv` — phòng, sức chứa, máy chiếu, slot bận, trùng giảng viên, thứ tự trước-sau, cặp xung đột, ngân sách)

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

Vai do nhóm tự chia theo hai phần của lab:

- **Environment:** task, `reset` / action / `step`, chỗ model làm việc.
- **Verifier:** code trả PASS hoặc FAIL kèm lý do, và một ca đã thử lừa verifier (kết quả, và cách vá nếu lách được).
- **Dataset và README:** số lượt sinh, số giữ, vài mẫu bị loại kèm lý do, giới hạn còn thiếu.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Đoàn Trí Hùng | 2A202603959 | Toàn bộ bài cá nhân (Environment, Verifier & Red-team, Dataset và README) |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## DoanTriHung-2A202603959

### Phần việc phụ trách

Phụ trách cả Phần 1 (environment, solver tham chiếu, verifier v1/v2, red-team) và Phần 2 (sinh rollout tương tác qua Ollama, lọc SFT/DPO, thống kê và viết README):
- Environment & solver: `src/env.py`, `src/solver.py`, `tests/test_env_solver.py`
- Verifier & red-team: `src/verifier.py`, `tests/test_redteam.py`
- Pipeline sinh & lọc dataset: `src/generate.py`, `src/filter_and_report.py`, `Makefile`, `data/*`, `README.md`

### Đóng góp cụ thể

- **Task & Environment**: Xây dựng `ScheduleEnv` sinh bài toán xếp lịch deterministic theo `seed`, có giao diện `reset` / `step` (`assign`, `unassign`, `submit`) và CSP backtracking solver (`src/solver.py`) để bảo đảm 100% task giải được và kiểm tra ngân sách chặt.
- **Verifier & Red-team**: Cài đặt `verify_v1` (ngây thơ) và `verify_v2` (đã vá). Thử 12 ca red-team (`tests/test_redteam.py`): `v1` bị lừa 9/12 ca (lịch rỗng, bỏ bớt phiên khó, nhiều khối JSON, `slot(A) == slot(B)`, cặp xung đột khác phòng, giả mạo `cost: 0`, `slot: true`, trùng/bịa phiên, spam >30k ký tự); `v2` chặn đúng 12/12 ca (bao gồm lỗi `TRUNCATED_JSON` phát hiện khi chạy pilot). Trên dữ liệu model thật (113 lượt LLM), `v2` chặn thêm 1 ca `v1` chấm nhầm PASS (`seed=7, attempt=2, turn=1`, model bỏ phiên `T1`).
- **Dataset**: Chạy `qwen2.5:1.5b` (Ollama local CPU, `lite`, `seed 0..9`, `k=4`, `max_turns=3`, `temperature=0.75`): sinh 40 episode (113 lượt LLM), `verify_v2` chấm 9/40 PASS (3 lượt 1 + 6 lượt sửa) và 31/40 FAIL; sau dedupe giữ 7 mẫu SFT (`data/dataset_sft.jsonl`), ghép 5 cặp DPO (`data/dataset_dpo.jsonl`), lưu 31 mẫu bị loại kèm mã lỗi và lý do (`data/rejected_samples.jsonl`).
- **AI coding assistant**: Có sử dụng AI coding assistant (**Antigravity**) hỗ trợ lập trình, kiểm thử và tổng hợp báo cáo; đã kiểm tra lại toàn bộ điều kiện verifier và số liệu bằng script chạy thực tế.

### Bằng chứng

- File code & dữ liệu: `src/env.py`, `src/solver.py`, `src/verifier.py`, `src/generate.py`, `src/filter_and_report.py`, `tests/test_env_solver.py`, `tests/test_redteam.py`, `data/raw_rollouts.jsonl`, `data/dataset_sft.jsonl`, `data/dataset_dpo.jsonl`, `data/rejected_samples.jsonl`, `data/metrics.json`.
- Lệnh người khác chạy lại để xác minh toàn bộ test, bảng red-team và tính lại chính xác số sinh / giữ / loại (không cần Ollama):
  - `python3 -m unittest discover -s tests -v`
  - `python3 -m tests.test_redteam`
  - `python3 -m src.filter_and_report --input data/raw_rollouts.jsonl --out-dir data`
- Phần chưa chạy: chưa sinh dataset quy mô lớn ở mức `easy`/`medium`/`hard` (do máy chạy 100% CPU) và chưa train thử SFT/DPO — đã ghi rõ tình trạng và giới hạn trong `README.md`.
