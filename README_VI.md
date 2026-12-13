# TOTET · Thị giác hướng theo từng quả cho robot thu hoạch cà chua bi

[English](README.md) · [Kết quả thực nghiệm](docs/EXPERIMENTAL_RESULTS.md) · [Hướng dẫn chạy](docs/INSTALLATION.md) · [Bộ sơ đồ](docs/figures/DIAGRAMS.md)

TOTET nghiên cứu cách chọn một quả cà chua bi chín, ưu tiên giống thuôn dài, rồi xác minh **cuống riêng của chính quả đã chọn**. Trong một chùm dày, cuống của quả bên cạnh và thùy đài có thể cùng nằm trong hộp phát hiện. Từ góc nhìn ban đầu, robot chỉ cần tìm được quả mục tiêu. Khi camera đến gần, hệ thống mới có đủ cơ hội kiểm tra điểm tiếp giáp và đường cuống.

## Mục lục

[Quy trình](#quy-trình-nghiên-cứu) · [Trạng thái](#trạng-thái-và-kết-quả) · [Phần cứng và mô hình](#phần-cứng-và-mô-hình) · [Dữ liệu](#dữ-liệu-và-huấn-luyện) · [Dashboard](#dashboard-và-cách-mở) · [Mã nguồn](#cấu-trúc-mã-nguồn) · [Hướng nghiên cứu](#hướng-nghiên-cứu-và-trích-dẫn)

## Quy trình nghiên cứu

```mermaid
flowchart LR
  S[Quét chùm] --> C[Chọn quả chín]
  C --> L[Khóa danh tính]
  L --> V[Đưa camera lại gần và xác nhận đúng quả]
  V --> T[Truy từ quả qua đài đến cuống riêng]
  T -->|Cuống khuất hoặc có nhiều đường| V
  T --> D[Đối chiếu XYZ và hướng cuống]
  D --> R[Duyệt bằng chứng]
```

Người vận hành di chuyển camera. Mở rộng crop lấy thêm pixel ở biên; thay đổi điểm nhìn mới có thể làm lộ phần cuống bị che. Chu trình vật lý dự kiến còn cần xác minh vị trí, vùng an toàn, đầu công tác và quyền thực thi trước khi thu một quả, sau đó mới quét lại chùm. Giao thức cắt vẫn chờ xác nhận. `PROTOCOL_PENDING=true` · `READY_FOR_CUT=false` · `execution_authorized=false`. [Quy trình quan sát](docs/ACTIVE_VISION.md)

## Trạng thái và kết quả

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Laboro phát hiện độ chín | PASS trên validation | 58 ảnh, box mAP50 0,878 và mAP50–95 0,727 |
| Segmentation V6 | PASS, bốn lượt train r2 đã hoàn tất | A Full đạt mask AP50–95 chung 0,442. Riêng cuống đạt 0,271 khi chạy lại validation |
| Adaptive ROI | PASS về giữ trọn cuống | Tăng từ 11/20 lên 14/20 target development |
| Truy đúng cuống từ mask dự đoán | FAIL theo mục tiêu chấp nhận trace | Cả bốn phương án đều từ chối 20/20. Với mask toàn ảnh đã duyệt, thuật toán truy đúng 10/20 |
| Hoàn thiện nhãn V6.4 | PASS về kiểm tra revision/schema | 33 ảnh có thao tác, 8 ảnh đủ schema, 0 ảnh đủ điều kiện train/val mới |
| Adaptive Scheduler trên Pi | PASS theo bàn giao replay | Soak 610,02 giây, Laboro 7,41 FPS, stereo/VERIFY 2,47 Hz |
| Độ chính xác liên kết độc lập, XYZ quả thật và tốc độ Pi live sau tối ưu | UNKNOWN | Chưa có phép đo đủ để kết luận |
| Pose riêng V6 và V6 Segmentation HEF | BLOCKED | Thiếu keypoint đã duyệt và kiểm chứng V6 trên Hailo thật |
| Tích hợp đầu cắt và thao tác thu hoạch | PLANNED | Chưa có thử nghiệm cắt vật lý |

## Phần cứng và mô hình

Trên laptop RTX 3060 6 GiB, ZED 2 truyền ảnh qua USB. ZED SDK tạo RGB-D, CUDA phục vụ suy luận. Trên Raspberry Pi 5, OpenCV/StereoSGBM khớp hai ảnh toàn khung, Hailo-8L qua PCIe chạy mạng tương thích, LCD 1602 qua I²C hiển thị trạng thái và dashboard truy cập qua LAN. Một tiến trình sở hữu NPU và một worker sở hữu camera. V5.3.3 đo được 3,24 FPS với camera thật trong 301 giây. Các số đo sau tối ưu đến từ replay. [Sơ đồ phần cứng](docs/HARDWARE_ARCHITECTURE.md) · [Bảng đo Pi](docs/EDGE_DEPLOYMENT.md)

| Thành phần | Vai trò |
|---|---|
| Laboro YOLO11n | Nhận biết chín hoàn toàn, chín một phần, xanh; cung cấp quả để người dùng chọn |
| V6 YOLO11n-seg | A ROI tách quả, đài, cuống; A Full bổ sung ngữ cảnh khi cần. B Full và B ROI dùng đối chứng |
| WUR Detect và hai mạng Pose | Cung cấp ngữ cảnh thân chính, cuống chùm và cuống lá |
| CNN crop | Đối chứng độ chín trên vùng quả; số lỗi báo chín ở quả chưa chín tăng trong phép so sánh lịch sử |
| RGB-D | Lấy mẫu XYZ dọc skeleton quan sát được, lọc ngoại lai và ước lượng tiếp tuyến khi đủ dữ liệu |

Mỗi đầu ra giữ class map, ngưỡng và SHA model riêng. Session, frame, timestamp, target ID và phép đổi tọa độ ROI phải khớp trước khi kết hợp. Có nhiều đường cuống hợp lý thì ghi lý do từ chối và cần góc mới. [Kiến trúc mô hình](docs/MODEL_ARCHITECTURE.md) · [Hợp đồng fusion và module](docs/SYSTEM_ARCHITECTURE.md) · [Thuật toán truy](docs/ALGORITHMS.md) · [Hình học RGB-D](docs/RGBD_GEOMETRY.md)

## Dữ liệu và huấn luyện

Laboro gồm 231/58/73 ảnh train/val/test chính thức sau khi tách validation từ phần train. WUR cung cấp nhãn cấu trúc cây và sáu landmark trên từng ROI. Nguồn segmentation V6 có 458 ảnh COCO, thiếu quan hệ sở hữu quả–cuống. Polygon nguồn, đề xuất AI và liên kết người dùng đã duyệt được lưu với provenance riêng. Khi một quả gồm nhiều mảnh, revision giữ nguyên từng thành phần; nếu xuất thành một polygon làm sai mask, bản xuất đó được cách ly. Cohort 24 ảnh độc lập đang chờ đối chiếu. [Bộ dữ liệu và annotation](docs/DATASET_AND_ANNOTATION.md)

Bốn lượt train V6 dùng ảnh 640, batch 4, AMP và early stopping. Số epoch thực tế là 100/42/24/24. Các biến thể có tập validation khác nhau; phép thử sáu ảnh chung và đối chứng trên mask đã duyệt trả lời các câu hỏi khác. Các đường loss, P/R, box/mask AP, kết quả theo từng lớp, P50/P95 và VRAM đều có đơn vị và mẫu số trong báo cáo. [Kết quả và biểu đồ](docs/EXPERIMENTAL_RESULTS.md) · [SHA256 model](docs/evidence/artifacts.csv)

## Dashboard và cách mở

![Hàng thông số từ dashboard ZED thật](docs/figures/dashboard.png)

Ảnh bên dưới là kết quả suy luận Laboro đã lưu trên ảnh cà chua Roma của Steffen Bauer, CC BY 4.0, dùng làm đối chứng kích thước. Ảnh chỉ có RGB. [Nguồn ảnh và chỉnh sửa](docs/figures/ATTRIBUTION.md)

<img src="docs/figures/laboro-inference.jpg" width="380" alt="Kết quả Laboro trên ảnh cà chua Roma">

Trong PowerShell, từ thư mục gốc có môi trường nghiên cứu:

```powershell
.\.venv\Scripts\python.exe experiments\fruit_guided_pedicel_v6\research_dashboard.py --images docs/figures/demo --device cpu --port 8798
```

Mở `http://127.0.0.1:8798/` bằng Cốc Cốc. Các tab suy luận cần checkpoint đúng SHA. Trên laptop đã cài ZED SDK, chạy `START_TOMATO_V62_LIVE.bat` rồi mở cổng 8796 để dùng camera. [Cài đặt, khôi phục model, dry-run và resume](docs/INSTALLATION.md) · [Xử lý lỗi](docs/TROUBLESHOOTING.md)

## Cấu trúc mã nguồn

| Thư mục | Nội dung |
|---|---|
| `scripts/`, `tests/`, `train.ps1` | Chuẩn hóa Laboro, kiểm tra dữ liệu, chạy pipeline Windows |
| `harvest_ai/` | WUR, Active Vision, quản lý revision, camera và dashboard |
| `experiments/fruit_guided_pedicel_v6/` | Segmentation, truy cuống, pose, công cụ duyệt và lệnh BAT |
| `experiments/ripeness_yolo_vs_cnn/` | CNN và so sánh trên cùng detection |
| `docs/evidence/`, `docs/figures/` | Số liệu, checksum, đồ thị, ảnh và 13 sơ đồ kỹ thuật |

## Hướng nghiên cứu và trích dẫn

Ưu tiên tiếp theo là xác nhận liên kết trên cohort độc lập, thu pilot nhiều góc trên quả thật và đo sai số 3D bằng vật chuẩn. Cần thống nhất cách gán P1 trước khi huấn luyện Pose. Bảng Pi ghi rõ nguồn là checkpoint bàn giao ngày 10/12/2026. [Lộ trình](docs/RESEARCH_ROADMAP.md) · [Lịch sử phát triển](CHANGELOG.md)

Khi trích dẫn, dùng tên dự án TOTET, revision Git và ngày truy cập. Thông tin tác giả cá nhân, đơn vị và giấy phép code/model đang chờ chủ dự án xác nhận. Xin ghi nhận tác giả dataset, các nghiên cứu và công cụ nguồn mở trong thư mục tham khảo. [Tài liệu tham khảo](docs/REFERENCES.md) · [BibTeX](docs/references.bib) · [Biên bản công bố](GITHUB_PUBLICATION_REPORT.md)
