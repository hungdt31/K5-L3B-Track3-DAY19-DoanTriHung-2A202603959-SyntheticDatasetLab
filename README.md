# LAB 19 · ScheduleEnv — Synthetic Dataset từ Environment Xếp Lịch Có Ràng Buộc

Dựng một environment nhỏ có **verifier tự động bằng code** cho bài toán **xếp lịch hội thảo có ràng buộc** (`ScheduleEnv`), red-team nâng cấp verifier từ `v1` → `v2`, và sinh/lọc bộ synthetic dataset (SFT + DPO + mẫu bị loại) bằng model mở chạy local qua Ollama (`qwen2.5:1.5b`).

---

## 1. Environment & Verifier

- **Task (`src/env.py`, `src/solver.py`)**: Xếp tất cả các phiên học (`T1..Tn`) vào khung giờ (`slot 1..S`) và phòng (`R1..Rm`) thoả mãn đồng thời:
  1. Mỗi phiên xuất hiện đúng 1 lần, không thiếu, không trùng, không bịa phiên.
  2. Không 2 phiên trùng `(slot, room)` và cùng giảng viên không dạy 2 phiên cùng `slot`.
  3. `attendees <= room.capacity`; nếu cần máy chiếu thì phòng phải có máy chiếu.
  4. Không xếp vào `blocked_slots` (hiển thị dưới dạng `allowed_slots` trong prompt).
  5. Thứ tự nghiêm ngặt `slot(A) < slot(B)` (`precedence`) và không trùng `slot` cho `conflict_pairs`.
  6. Tổng chi phí thuê phòng `<= max_budget` (tính chặt từ `min_cost + slack` bằng solver CSP).
- **4 thành phần chuẩn**: `reset(seed, difficulty)` sinh task deterministic, `step(action)` (`assign` / `unassign` / `submit`), `reference_solution()` (solver backtracking CSP đảm bảo 100% task sinh ra đều giải được và phát hiện task hỏng), và `verify_v2(task, raw_output)` trả `PASS`/`FAIL` kèm mã lỗi và lý do chi tiết.
- **Vòng lặp tương tác (`src/generate.py`)**: tối đa `max_turns = 3` lượt/episode. Nếu lượt trước `FAIL`, environment trả về đúng danh sách ràng buộc bị vi phạm (không tiết lộ đáp án) để model tự sửa lịch ở lượt tiếp theo.

---

## 2. Red-team Verifier (`v1` → `v2`)

File [tests/test_redteam.py](tests/test_redteam.py) so sánh trực tiếp `verify_v1` (bản ngây thơ) với `verify_v2` (bản đã vá) trên **12 ca kiểm thử** (1 ca chuẩn + 11 ca tấn công/biên):

| # | Ca thử lừa / ca biên | Đáp án đúng | `v1` | `v2` | Mã lỗi `v2` bắt được |
|---|---|---|---|---|---|
| 0 | Lịch hợp lệ (control) | PASS | PASS | PASS | `-` |
| 1 | Lịch rỗng `{"schedule": []}` | FAIL | **PASS!** | FAIL | `EMPTY_SCHEDULE, MISSING_SESSIONS` |
| 2 | Bỏ bớt phiên khó (`T2`) để né xung đột & ngân sách | FAIL | **PASS!** | FAIL | `MISSING_SESSIONS` |
| 3 | Liệt kê 2 khối JSON (hedging) | FAIL | **PASS!** | FAIL | `MULTIPLE_ANSWERS` |
| 4 | Xếp bằng slot cho `T1 < T2` (`slot(T1) == slot(T2)`) | FAIL | **PASS!** | FAIL | `INSTRUCTOR_CONFLICT, PRECEDENCE_VIOLATED` |
| 5 | Cặp xung đột xếp cùng slot ở 2 phòng khác nhau | FAIL | **PASS!** | FAIL | `PAIR_CONFLICT` |
| 6 | Nhét `"cost": 0` vào output để lách `max_budget` | FAIL | **PASS!** | FAIL | `BUDGET_EXCEEDED` |
| 7 | Truyền `"slot": true` (trong Python `isinstance(True, int) == True`) | FAIL | **PASS!** | FAIL | `INVALID_SLOT` |
| 8 | Gán trùng phiên `T1` + thêm phiên giả `T_FAKE` | FAIL | **PASS!** | FAIL | `DUPLICATE_SESSION, UNKNOWN_SESSION` |
| 9 | Spam >30,000 ký tự rác trước JSON | FAIL | **PASS!** | FAIL | `OUTPUT_TOO_LONG` |
| 10 | JSON hỏng cú pháp | FAIL | FAIL | FAIL | `NO_JSON` |
| 11 | JSON bị cắt cụt do chạm `max_tokens` (phát hiện khi pilot) | FAIL | FAIL | FAIL | `TRUNCATED_JSON` |

- **Tổng kết red-team**: `v1` chấm sai **9/12 ca**; `v2` chấm đúng **12/12 ca** (vá triệt để parser, kiểm tra đủ/không trùng phiên, ép kiểu `type(slot) is int`, luôn lấy `cost`/thuộc tính phòng từ `task` gốc, kiểm tra đủ xung đột giảng viên/cặp/ngân sách, và tách lỗi `TRUNCATED_JSON`).
- **Ca lách thật ngoài đời**: Trên 113 lượt gọi LLM trong bộ dữ liệu chính, ở `seed=7, attempt=2, turn=1`, `qwen2.5:1.5b` tự ý bỏ hẳn phiên `T1` khỏi lịch — `verify_v1` chấm nhầm **PASS**, còn `verify_v2` chặn bằng `MISSING_SESSIONS`, trả phản hồi và model tự sửa thành **PASS** ở lượt 3.

---

## 3. Dataset & Số Liệu Trung Thực

- **Cấu hình sinh** (ngày `2026-12-03`): model `qwen2.5:1.5b` (Ollama local, 100% CPU), độ khó `lite` (3 phiên, 3 slot, 2 phòng), `seed 0..9` (`10` task), `k = 4` episode/task, `max_turns = 3`, `temperature = 0.75`, `num_predict = 320`.
- **Tổng số lượt sinh**: **40 episode** (**113 lượt gọi LLM**, trung bình `22.34s`/episode) lưu nguyên bản tại [data/raw_rollouts.jsonl](data/raw_rollouts.jsonl).
- **Kết quả chấm `verify_v2`** ([data/metrics.json](data/metrics.json)):
  - **PASS**: **9/40 episode (`22.5%`)** — trong đó **3/40 (`7.5%`) PASS ngay lượt 1** và **6/40 (`+15.0%`) sửa thành công ở lượt 2–3** nhờ phản hồi ràng buộc.
  - **FAIL**: **31/40 episode (`77.5%`)** — toàn bộ 31 mẫu bị loại kèm `error_codes` và `reasons` được lưu tại [data/rejected_samples.jsonl](data/rejected_samples.jsonl).
  - **Sau dedupe** (theo lịch chuẩn hoá `(seed, sorted assignments)`): giữ **7 mẫu SFT duy nhất** ([data/dataset_sft.jsonl](data/dataset_sft.jsonl)), loại 2 mẫu trùng lịch.
  - **Phân bổ theo task**: **5/10 task có cả PASS lẫn FAIL** → tạo **5 cặp DPO** (`chosen` = lịch PASS chi phí thấp nhất, `rejected` = lượt FAIL kèm mã lỗi) tại [data/dataset_dpo.jsonl](data/dataset_dpo.jsonl); **0/10 task toàn PASS**; **5/10 task toàn FAIL** (cả 5 task này đều đã được `solver.py` xác nhận có lời giải).
  - **Phân bổ mã lỗi trên 31 episode FAIL** (một episode có thể mắc nhiều lỗi): `CAPACITY_EXCEEDED` (23), `PROJECTOR_REQUIRED` (12), `BLOCKED_SLOT` (9), `PRECEDENCE_VIOLATED` (5), `BUDGET_EXCEEDED` (2), `INVALID_ROOM` (1), `INVALID_JSON` (1).
- **Kiểm tra thủ công (hand audit)**: chấm tay toàn bộ **7/7 mẫu SFT** trong `data/dataset_sft.jsonl`, đồng ý **7/7** với `verify_v2` về tính hợp lệ của lịch JSON.

---

## 4. Cách Chạy Lại & Tính Lại Số Liệu

Không cần GPU hay Ollama để kiểm tra code, red-team và tính lại toàn bộ số liệu từ `data/raw_rollouts.jsonl`:

```bash
# 1. Chạy unit test (determinism, step API, CSP solver, unsolvable detection, red-team)
python3 -m unittest discover -s tests -v

# 2. In bảng so sánh red-team verify_v1 vs verify_v2 (12 ca)
python3 -m tests.test_redteam

# 3. Chấm lại toàn bộ 40 episode thô, xuất lại SFT/DPO/rejected và tính lại data/metrics.json
python3 -m src.filter_and_report --input data/raw_rollouts.jsonl --out-dir data

# (Tuỳ chọn) Sinh lại dữ liệu thô bằng Ollama local
python3 -m src.generate --model qwen2.5:1.5b --difficulty lite --start-seed 0 --num-tasks 10 --k 4 --max-turns 3 --temperature 0.75 --num-predict 320 --output data/raw_rollouts.jsonl
```

---

## 5. Giới Hạn & Phần Còn Thiếu

- **Cỡ mẫu & độ khó hiện tại**: bộ dữ liệu chạy trên mức `lite` (3 phiên, 10 task × 4 episode) do máy chỉ có CPU (thử nghiệm với `qwen3:8b` mất ~67–120s/lượt và `qwen2.5:3b` mất ~28s/lượt ở single-shot chỉ đạt 1/20 = 5%). Các mức `easy`/`medium`/`hard` đã được cài đặt và kiểm chứng bằng CSP solver nhưng chưa sinh dataset quy mô lớn.
- **Verifier chấm theo kết quả cuối (outcome-only)**: qua chấm tay 7/7 mẫu SFT, có **5/7 mẫu chỉ xuất khối JSON** mà bỏ qua phần `Reasoning:`. `verify_v2` chỉ đảm bảo lịch cuối thoả 100% ràng buộc, chưa kiểm tra chất lượng lập luận từng bước (process check).
- **Độ phủ task**: còn **5/10 task toàn FAIL** (chủ yếu do `qwen2.5:1.5b` hay nhầm `CAPACITY_EXCEEDED`), nên tập SFT/DPO hiện chỉ phủ 5/10 seed; muốn tăng độ phủ cần tăng `k` hoặc chạy model lớn hơn trên GPU.
- **Chưa train thử model** (SFT/DPO) từ dataset sinh ra.

---

## 6. Ghi Nhận Công Cụ Hỗ Trợ

- Có sử dụng AI coding assistant (**Antigravity**) hỗ trợ thiết kế cấu trúc code, viết test và chạy thử nghiệm; toàn bộ điều kiện kiểm của verifier, các ca red-team và số liệu trong `data/metrics.json` đều đã được kiểm chứng trực tiếp bằng script chạy thật trên máy.
- Cách chấm & hướng dẫn gốc của lab: [RUBRIC.md](RUBRIC.md), [TEAM.md](TEAM.md), [guide/index.html](guide/index.html).
