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

`kb/phenikaa_kb.json`: 31 mục, đều là đoạn trích nguyên văn: 28 mục từ sổ tay sinh viên và 3 mục từ thủ tục của Ban Đào tạo (`kb/sources/`). Mỗi mục có mã, link, điều kiện áp dụng
(`applies_only_if`) và nội dung sổ tay không nêu (`not_stated`). Dựng lại khi sổ tay đổi:

```
python -m decision_support.build_kb <phần 1> <phần 2>
```

Tải phần 1 tại https://sotaysv.phenikaa-uni.edu.vn/home/llms-full.txt và phần 2 tại https://sotaysv.phenikaa-uni.edu.vn/home/llms-full.txt/1
