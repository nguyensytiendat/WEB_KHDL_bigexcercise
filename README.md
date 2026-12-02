# Web dự báo chuyển vị mặt đất

Ứng dụng này chạy độc lập trong thư mục `webapp`; không sửa notebook, mã nguồn, CSV hay kết quả hiện có. Mặc định đọc `zheng_hinh5c.csv` ở thư mục dự án cha. Có thể tải lên CSV khác với các cột `site`, `date`, `displacement_mm`.

## Chạy trên Windows

Mở PowerShell tại thư mục dự án:

```powershell
py -3.14 -m venv webapp\.venv
webapp\.venv\Scripts\python.exe -m pip install -r webapp\requirements.txt
.venv\Scripts\python.exe webapp\run_app.py
```

Mở URL được Streamlit in ra, thường là `http://localhost:8501`. Các gói giao diện nằm trong `webapp\.venv`; lệnh cuối dùng Python của dự án để giữ nguyên pandas/scikit-learn đã có mà không cài thêm gói vào `.venv` hiện tại.

## Dữ liệu

CSV cần có đúng một giá trị cho mỗi cặp điểm/tháng. Tháng bị thiếu được giữ nguyên là khoảng trống, không nội suy. Số âm biểu thị chuyển dịch xuống. Kết quả tương lai không có số đo thực tế để đối chiếu.

## Thuật toán

`Tự động chọn` so sánh SVR, Random Forest và Gradient Boosting bằng kiểm định tiến theo thời gian. Có thể chọn riêng từng thuật toán hoặc CatBoost; mỗi lựa chọn được tinh chỉnh theo MAE kiểm định thời gian rồi đánh giá trên 20% tháng cuối.

## Đưa lên Google Cloud Run trong Firebase project

Streamlit cần kết nối WebSocket, vì vậy ứng dụng được đóng gói để chạy trực tiếp trên Cloud Run. Cloud Run có thể dùng cùng Google Cloud project với Firebase; URL sau triển khai thường có dạng `*.run.app`. Chưa cấu hình Firebase Hosting rewrite vì tài liệu Firebase không xác nhận hỗ trợ WebSocket cho đường truyền này.

Yêu cầu: cài Google Cloud CLI, đăng nhập bằng `gcloud auth login`, chọn Firebase/Google Cloud project bằng `gcloud config set project PROJECT_ID`, và bật billing cùng Cloud Build, Artifact Registry, Cloud Run APIs. Cloud Run yêu cầu billing account; kiểm tra chi phí trước khi triển khai. Thay `PROJECT_ID` bằng project ID thật:

```powershell
gcloud artifacts repositories create apps --repository-format=docker --location=asia-east1
gcloud builds submit --config webapp/cloudbuild.yaml --substitutions=_IMAGE=asia-east1-docker.pkg.dev/PROJECT_ID/apps/sut-lun-forecast .
gcloud run deploy sut-lun-forecast --image asia-east1-docker.pkg.dev/PROJECT_ID/apps/sut-lun-forecast --region asia-east1 --port 8080 --memory 2Gi --timeout 3600 --max 2 --no-allow-unauthenticated
```

Lệnh cuối giữ ứng dụng riêng tư: người dùng cần được cấp quyền Cloud Run Invoker và đăng nhập Google. Chỉ chạy sau khi đã chọn đúng project và chủ project đã bật billing. Firebase Hosting domain (`*.web.app`) có thể được cân nhắc sau khi xác nhận WebSocket hoạt động qua Hosting; nếu không, dùng URL Cloud Run do lệnh deploy trả về.