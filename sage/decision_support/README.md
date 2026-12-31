# Hỗ trợ quyết định – bước 1: gói bằng chứng

Chạy từ thư mục `sage/` (dữ liệu đặt như README chính):

```
python -m decision_support.evidence_pack oulad
python -m decision_support.evidence_pack uci
python -m decision_support.select_pilot 30 20
```

- `results/evidence/{oulad,uci}/packs.jsonl`: mỗi dòng là một sinh viên, dùng làm đầu vào cho LLM.
- `results/evidence/pilot_cases.json`: hồ sơ cho pilot, chọn đều theo mức ưu tiên và mức đồng thuận, không nhìn nhãn.
- `results/evidence/private/`: nhãn và bảng nối mã, chỉ dùng khi chấm; không đưa cho LLM hoặc người chấm.

Yếu tố của mô hình là TreeSHAP trên thành phần XGBoost của SAGE, gộp theo nhóm ý nghĩa. Yếu tố làm tăng nguy cơ chỉ được giữ
khi chiếm ít nhất 5% tổng |TreeSHAP| và sinh viên có ít nhất một số đo bất lợi so với giá trị thường gặp.

## Kho tri thức (cho bước RAG)

`kb/phenikaa_kb.json`: 41 mục, đều là đoạn trích nguyên văn: 25 mục từ sổ tay sinh viên, 10 mục từ Quy chế đào tạo số 1528/QĐ-ĐHP-ĐT, 3 mục từ thủ tục của Ban Đào tạo và 3 mục từ Quy chế công tác sinh viên số 4705/QĐ-ĐHP-CTSV&KN (`kb/sources/`). Mỗi mục có mã, link, điều kiện áp dụng
(`applies_only_if`) và nội dung sổ tay không nêu (`not_stated`). Dựng lại khi sổ tay đổi:

```
python -m decision_support.build_kb <phần 1> <phần 2>
```

Tải phần 1 tại https://sotaysv.phenikaa-uni.edu.vn/home/llms-full.txt và phần 2 tại https://sotaysv.phenikaa-uni.edu.vn/home/llms-full.txt/1

## Bước 2: Gemini soạn dự thảo gợi ý

Cần biến môi trường `GEMINI_API_KEY` (không ghi key vào code). Chỉ dùng thư viện chuẩn của Python.

```
python -m decision_support.generate --check      # thử key và tên mô hình
python -m decision_support.generate --dry-run    # xem prompt, không gọi API
python -m decision_support.generate              # 10 hồ sơ thử
```

- `a1`: SAGE + mẫu cố định viết sẵn trong `templates.py`, không dùng LLM và không gọi mạng.
- `nokb`: SAGE + Gemini, không có tài liệu quy định. `fullkb`: đưa toàn bộ kho tri thức vào prompt, làm mốc so sánh cho RAG.
- Kết quả đọc ở `results/evidence/llm/{model}/xem_ket_qua_v5.html`. Mỗi file JSON lưu mô hình, phiên bản prompt, mã sha256 của prompt và số token.
- `--eval` chạy 40 hồ sơ chính thức trong `eval_cases.json` (chọn bằng `select_pilot --eval`, không trùng 50 hồ sơ đã dùng), chỉ dùng sau khi đã khóa phiên bản.
- `freeze.py` ghi mã băm của prompt, kho tri thức và code vào `frozen.json`. `--eval` dừng lại nếu có tệp nào khác bản đã chốt.
- 50 hồ sơ trong `pilot_cases.json` dùng để chỉnh hệ thống, không dùng để đánh giá cuối: 10 hồ sơ cho v1 đến v4, 40 hồ sơ còn lại là vòng 1 với v4. Prompt nằm trong `prompts/`; khi sửa thì tạo phiên bản mới (v1 đến v4 giữ lại để đối chiếu).

Từ v5, LLM không nhận số liệu của nhóm (E2, E3) và không phải tự so sánh: `facts.py` tính sẵn "cao hơn / thấp hơn / ngang mức thường gặp" và xu hướng "tăng dần / giảm dần / gần như không đổi". Lý do: ở vòng 1 với v4, đọc tay 40 bản A4 thấy 6 bản có lỗi mà bộ luật bỏ sót (lấy số của nhóm nói thành của sinh viên, nói sai xu hướng, so sánh sai).

## Bước 3: truy xuất tài liệu (RAG)

```
python -m decision_support.retrieve                                        # xem mục được chọn, không gọi mạng
python -m decision_support.generate --model gemini-3.5-flash-lite --arm rag a4
```

- Từ các yếu tố TreeSHAP làm tăng nguy cơ, luật xác định tình huống cần hỗ trợ (nợ học phí, học phần không đạt, ít hoạt động trực tuyến...). Mỗi tình huống có một câu truy vấn và các loại hỗ trợ được phép.
- Lọc theo `support_types` rồi xếp hạng BM25 trên âm tiết và cặp âm tiết; lấy tối đa 4 mục mỗi tình huống, 8 mục mỗi sinh viên. Không cần thư viện ngoài, cùng đầu vào luôn ra cùng kết quả.
- Loại trước: tham vấn tâm lý; miễn giảm theo kết quả học và học bổng khi dữ liệu cho thấy sinh viên không đủ điều kiện.
- Dùng cùng prompt với `fullkb`, chỉ khác số tài liệu đưa vào, nên so được riêng tác động của việc truy xuất.

## Bước 4: kiểm tra dự thảo bằng luật

```
python -m decision_support.validate --model gemini-3.5-flash-lite
```

- Không gọi mạng, không sửa câu chữ của LLM. In bảng đếm lỗi theo phiên bản prompt và ghi `results/evidence/llm/{model}/kiem_tra.csv`.
- Bắt các lỗi: mã dẫn sai, số không có trong dữ liệu, sai đơn vị phần trăm, nhầm mức thường gặp, so sánh ngược chiều, nói sai xu hướng, nói điều hồ sơ không nêu, nhắc điều không được nhắc, đề xuất xử phạt, dùng thuật ngữ, lấy yếu tố tốt làm lý do.
- Cách `a4`: lấy bản nháp của `rag`; có lỗi thì đưa danh sách lỗi cho Gemini viết lại tối đa hai lần, chỉ nhận bản mới khi ít lỗi hơn. File kết quả lưu lỗi trước và sau.
- Trang xem kết quả của `a4` ghi "Đã đối chiếu tự động" hoặc "Cần xem kỹ" kèm câu có lỗi, và chèn số liệu thật dưới từng lý do để cố vấn đối chiếu nhanh.
- Sau đó code tự bổ sung lưu ý bị thiếu (hậu quả nợ học phí, thứ tự liên hệ khi gia hạn, phí hủy học phần, hạn đăng ký bổ sung).
- Bộ luật được viết sau khi đọc 50 hồ sơ trong `pilot_cases.json`, nên số lỗi trên các hồ sơ này không phải kết quả đánh giá.
