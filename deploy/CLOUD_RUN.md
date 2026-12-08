# Deploy bản demo công khai lên Cloud Run + Cloud SQL

Bản deploy này chạy ứng dụng ở chế độ giới hạn `DEMO_MODE`. Cloud SQL for PostgreSQL lưu cuộc
trò chuyện, lịch sử tin nhắn, quyền sở hữu phiên khách, hạn mức sử dụng hằng ngày, metadata tài liệu
và văn bản đã trích xuất. Ngữ cảnh của model được dựng lại từ lịch sử đã lưu mỗi khi có yêu cầu.
Bản demo có một sổ tay nhân sự giả lập được đóng gói trong image và lập chỉ mục khi instance khởi
động; file gốc do người dùng tải lên và chỉ mục Chroma nằm trên ổ đĩa tạm của Cloud Run. Khách và tài khoản đều có
thể chọn model Gemini và tải tối đa 5 tài liệu, mỗi tệp tối đa 10 MB. Tài liệu riêng được
tách theo trình duyệt khách hoặc tài khoản đăng nhập; tài liệu mẫu chỉ đọc. Ổ đĩa tạm có thể
bị xóa khi instance khởi động lại hoặc deploy revision mới, vì vậy không tải tài liệu nhạy
cảm hoặc cần lưu lâu dài. Ghi nhớ, MCP và các hành động vẫn tắt trong demo.

Tài liệu hỗ trợ PDF, DOCX, TXT, Markdown và ảnh PNG/JPG/WEBP/TIFF/BMP/HEIC/HEIF. PDF có text được trích xuất
trực tiếp; trang scan và ảnh được OCR bằng PaddleOCR PP-OCRv6 tiny tiếng Việt trên CPU, với
Tesseract tiếng Việt/Anh làm fallback. Không cần GPU hoặc API key. `OCR_ENGINE=auto` (mặc định)
ưu tiên PaddleOCR, `OCR_ENGINE=paddle` bắt buộc PaddleOCR, còn `OCR_ENGINE=tesseract` chỉ dùng
Tesseract. PaddleOCR tải model ở lần OCR đầu tiên và cache trên ổ tạm từng instance; lần đầu có
thể lâu hơn. Mỗi PDF chỉ OCR tối đa 15 trang scan, mỗi ảnh tối đa 40 megapixel. OCR chạy trong request tải
tệp nên phù hợp với tài liệu demo ngắn; PDF dài hoặc nhiều ảnh tải cùng lúc có thể mất lâu hơn.

## Trước khi deploy

1. Tạo instance Cloud SQL for PostgreSQL trong cùng project với Cloud Run. Tạo database
   `agentic_assistant`, user `agentic_app` có quyền tạo bảng và index trong schema `public`,
cấp `roles/cloudsql.client` cho service account runtime, và ghi lại Instance connection name.
Lưu URL kết nối socket Cloud SQL vào
   `.secrets/cloud-sql-url` (đã được Git bỏ qua), theo dạng
   `postgresql://agentic_app:URL_ENCODED_PASSWORD@/agentic_assistant?host=/cloudsql/PROJECT:REGION:INSTANCE`.
   Không đưa password vào Git.
2. Chuẩn bị Gemini API key. Tavily API key là tùy chọn, chỉ cần nếu muốn bật tìm kiếm web.
3. Cài Google Cloud CLI, đăng nhập, chọn project GCP có billing và chạy:
   `gcloud config set project YOUR_PROJECT_ID`.
4. Bật các API Cloud Run, Cloud Build, Artifact Registry và Secret Manager:

   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
     artifactregistry.googleapis.com secretmanager.googleapis.com sqladmin.googleapis.com
   ```

## Tạo secrets

Các lệnh dưới đây đọc Cloud SQL URL từ `.secrets/cloud-sql-url` (tệp này đã được Git bỏ qua) và
nhập Gemini key mà không hiện key trên màn hình. Không đặt key vào `--set-env-vars` hay
đưa key lên Git.

```bash
IFS= read -r DATABASE_URL < .secrets/cloud-sql-url
printf %s "$DATABASE_URL" | gcloud secrets create agentic-demo-database-url \
  --replication-policy=automatic --data-file=-
unset DATABASE_URL

read -rs 'GEMINI_KEY?Nhập Gemini API key: '; echo
printf %s "$GEMINI_KEY" | gcloud secrets create agentic-demo-gemini-key \
  --replication-policy=automatic --data-file=-
unset GEMINI_KEY
```

Cú pháp `read -rs 'TÊN?lời nhắc'` dùng cho zsh. Nếu secret đã tồn tại, thay
`gcloud secrets create TÊN` bằng `gcloud secrets versions add TÊN` và giữ nguyên
`--data-file=-`. Nếu bật Tavily, tạo thêm secret `agentic-demo-tavily-key` theo cách tương tự.

Tạo service account riêng và chỉ cấp quyền đọc các secrets cần dùng:

```bash
PROJECT_ID=$(gcloud config get-value project)
gcloud iam service-accounts create agentic-demo --display-name='Agentic demo'
for SECRET in agentic-demo-database-url agentic-demo-gemini-key; do
  gcloud secrets add-iam-policy-binding "$SECRET" \
    --member="serviceAccount:agentic-demo@$PROJECT_ID.iam.gserviceaccount.com" \
    --role=roles/secretmanager.secretAccessor
done
```

Nếu dùng Tavily, cấp cùng quyền trên secret `agentic-demo-tavily-key`.

Cấp quyền Cloud SQL Client cho service account runtime:

```bash
PROJECT_ID=$(gcloud config get-value project)
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:agentic-demo@$PROJECT_ID.iam.gserviceaccount.com" \
  --role=roles/cloudsql.client
```

## Deploy

Chạy lệnh từ thư mục gốc của repository. Khi deploy từ source, Cloud Run sẽ dùng
Dockerfile trong project. Quá trình build có thể mất vài phút vì ứng dụng có các thư
viện xử lý tài liệu và truy xuất dữ liệu. Nếu Docker đang chạy trên máy, bạn có thể
kiểm tra image trước bằng `docker build -t agentic-assistant-demo .`.

```bash
gcloud run deploy agentic-assistant-demo --source . \
  --region asia-southeast1 \
  --add-cloudsql-instances=YOUR_PROJECT_ID:asia-southeast1:YOUR_CLOUD_SQL_INSTANCE \
  --service-account="agentic-demo@$(gcloud config get-value project).iam.gserviceaccount.com" \
  --allow-unauthenticated \
  --min-instances=0 --max-instances=1 --concurrency=8 \
  --cpu=1 --memory=4Gi --timeout=300 \
  --set-env-vars='DEMO_MODE=true,DEMO_COOKIE_SECURE=true,DEMO_DAILY_CHATS_PER_VISITOR=5,DEMO_DAILY_CHATS_TOTAL=50,DEMO_DAILY_CONVERSATIONS_PER_VISITOR=5,DEMO_DAILY_CONVERSATIONS_TOTAL=50,DEMO_MAX_DOCUMENTS_PER_OWNER=5,DATABASE_PATH=/tmp/agentic-demo/app.db,UPLOAD_DIR=/tmp/agentic-demo/uploads,RAG_STORE_DIR=/tmp/agentic-demo/chroma,GEMINI_MODEL=gemini-3.1-flash-lite,RAG_RERANK_ENABLED=true,RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3-int8,RAG_SEARCH_TIMEOUT_SECONDS=90' \
  --set-secrets='DATABASE_URL=agentic-demo-database-url:latest,GEMINI_API_KEY=agentic-demo-gemini-key:latest'
```

Nếu Tavily đã được cấu hình, thêm `,TAVILY_API_KEY=agentic-demo-tavily-key:latest` vào
giá trị của `--set-secrets`. Deploy từ source sử dụng Cloud Build và Artifact Registry;
hãy theo dõi mức sử dụng của các dịch vụ đó cùng Cloud Run và Cloud SQL.

CI/CD cũng đặt `--max-instances=1`. Cloud Run vẫn tự tăng/giảm trong phạm vi 0–1 instance;
không tự mở rộng thành nhiều instance. Lý do là tài liệu tải lên và chỉ mục Chroma đang nằm
trên ổ tạm riêng của từng instance. Nếu tăng số instance ngay, một lượt chat có thể được gửi
đến instance không chứa tài liệu vừa tải lên. Muốn mở rộng nhiều instance cần chuyển tài liệu
và chỉ mục sang kho dùng chung trước, rồi cập nhật cả lệnh deploy và workflow CI/CD.

## Bật đăng ký và đăng nhập (Firebase Authentication)

Tạo Firebase project gắn với Google Cloud project của Cloud Run, thêm Web app, bật
**Authentication → Sign-in method → Email/Password** và **Google**. Thêm tên miền chính xác
của Cloud Run vào **Authentication → Settings → Authorized domains**. Lấy `Project ID`,
`Web API key` và `authDomain` trong cấu hình Web app. Đây là cấu hình công khai cho SDK;
Gemini, Tavily và database URL vẫn phải nằm trong Secret Manager.

Để link trong email mở trang đặt lại mật khẩu của ứng dụng (có hai ô nhập mật khẩu), vào
**Authentication → Templates → Password reset → Customize action URL** và đặt URL thành
`https://YOUR_CLOUD_RUN_DOMAIN/reset-password`. Thay `YOUR_CLOUD_RUN_DOMAIN` bằng domain
Cloud Run thực tế, không thêm dấu `/` ở cuối. Nếu dùng domain riêng, domain đó cũng phải
nằm trong **Authorized domains**. Sau đó gửi email reset mới để kiểm tra; link cũ vẫn dùng
trình xử lý mặc định của Firebase.

Sau khi người chủ đã đăng ký và xác minh email, lấy Firebase UID của tài khoản đó tại
**Authentication → Users**. Chỉ UID này được nhận vai trò `owner` từ cấu hình server.

```bash
gcloud run services update agentic-assistant-demo \
  --region asia-southeast1 \
  --update-env-vars="FIREBASE_PROJECT_ID=YOUR_FIREBASE_PROJECT_ID,FIREBASE_WEB_API_KEY=YOUR_WEB_API_KEY,FIREBASE_AUTH_DOMAIN=YOUR_AUTH_DOMAIN,OWNER_FIREBASE_UID=YOUR_OWNER_UID"
```

Nếu chưa có UID chủ, có thể bật ba biến `FIREBASE_*` trước, tạo tài khoản, rồi thêm
`OWNER_FIREBASE_UID` bằng lệnh update tiếp theo. Bật auth không tự mở các chức năng ghi
dữ liệu của bản demo: tài liệu được lưu tạm trên Cloud Run và tách theo chủ sở hữu; memory,
MCP và action vẫn bị khóa. Hãy dùng object storage bền vững trước khi nhận tài liệu cần
được giữ qua các lần khởi động lại hoặc deploy.

### Trang quản trị demo

Sau khi `OWNER_FIREBASE_UID` được cấu hình và bạn đăng nhập đúng tài khoản đó, mở
`/admin` trên tên miền Cloud Run hoặc chọn **Quản trị demo** ở thanh bên. Trang này cho
phép xem lượt dùng trong ngày, thay quota mặc định cho khách/tài khoản/toàn demo, đặt quota
riêng cho tài khoản, reset lượt chat hoặc lượt tạo hội thoại của một tài khoản/khách, và xem
30 thao tác quản trị gần nhất. Mọi thay đổi được lưu trong cùng Cloud SQL database với quota nên
có hiệu lực qua các revision Cloud Run. Ngày quota được tính theo UTC; reset không xóa chat
hay tài liệu. Tài khoản owner được bảo vệ khỏi reset và quota riêng.

Các tài khoản xuất hiện trong bảng sau lần đầu đăng nhập vào ứng dụng. Khách được nhận diện
bằng mã băm gắn với cookie trình duyệt; xóa cookie hoặc đổi trình duyệt sẽ tạo mã khách mới.
Vì vậy trang này không thể hợp nhất hay nhận diện danh tính thật của khách dùng thử.

## Bật CD bằng GitHub Actions

Workflow `.github/workflows/ci.yml` chạy test trên mọi push và pull request. Job deploy
chỉ chạy khi push lên `main`, test thành công và đã cấu hình hai GitHub Variables bên
dưới. GitHub đăng nhập Google Cloud bằng Workload Identity Federation (OIDC), không cần
lưu service-account key JSON trong GitHub.

### 1. Tạo danh tính deployer và Workload Identity Federation

Chạy một lần trong Terminal, thay `PROJECT_NUMBER` bằng project number của GCP
(`355632411131` nếu vẫn là project `agentic-assistant-demo`):

```bash
PROJECT_ID=agentic-assistant-demo
PROJECT_NUMBER=355632411131
POOL_ID=github-actions
PROVIDER_ID=github
DEPLOYER=github-deployer

gcloud services enable iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  --project="$PROJECT_ID"

gcloud iam workload-identity-pools create "$POOL_ID" \
  --project="$PROJECT_ID" --location=global \
  --display-name="GitHub Actions deploys"

gcloud iam workload-identity-pools providers create-oidc "$PROVIDER_ID" \
  --project="$PROJECT_ID" --location=global --workload-identity-pool="$POOL_ID" \
  --display-name="agentic-assistant main branch" \
  --issuer-uri="https://token.actions.githubusercontent.com/" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition="assertion.repository == 'hoang-qn/agentic-assistant' && assertion.ref == 'refs/heads/main'"

gcloud iam service-accounts create "$DEPLOYER" \
  --project="$PROJECT_ID" --display-name="GitHub Actions deployer"

DEPLOYER_EMAIL="$DEPLOYER@$PROJECT_ID.iam.gserviceaccount.com"
RUNTIME_EMAIL="agentic-demo@$PROJECT_ID.iam.gserviceaccount.com"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$DEPLOYER_EMAIL" --role="roles/run.sourceDeveloper"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$DEPLOYER_EMAIL" --role="roles/serviceusage.serviceUsageConsumer"
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_EMAIL" \
  --project="$PROJECT_ID" --member="serviceAccount:$DEPLOYER_EMAIL" \
  --role="roles/iam.serviceAccountUser"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_EMAIL" \
  --project="$PROJECT_ID" \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL_ID/attribute.repository/hoang-qn/agentic-assistant" \
  --role="roles/iam.workloadIdentityUser"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$PROJECT_NUMBER-compute@developer.gserviceaccount.com" \
  --role="roles/run.builder"
```

Nếu pool hoặc provider đã tồn tại, bỏ qua lệnh tạo tương ứng. Nếu project number khác,
dùng số hiển thị trong **Google Cloud Console → IAM & Admin → Settings**.

### 2. Thêm GitHub Variables

Trong GitHub, mở **Settings → Secrets and variables → Actions → Variables → New repository variable**.
Thêm hai biến:

- `GCP_WORKLOAD_IDENTITY_PROVIDER`: giá trị đầy đủ dạng
  `projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/github-actions/providers/github`
- `GCP_DEPLOYER_SERVICE_ACCOUNT`: `github-deployer@agentic-assistant-demo.iam.gserviceaccount.com`

Sau khi cấu hình, push lên `main`. GitHub Actions chạy test trước; nếu pass thì build source
và deploy revision mới lên Cloud Run. Các environment variables và secrets đã cấu hình trên
Cloud Run được giữ lại khi deploy.

## Kiểm tra sau khi deploy

```bash
URL=$(gcloud run services describe agentic-assistant-demo \
  --region asia-southeast1 --format='value(status.url)')
curl -fsS "$URL/health"
curl -fsS "$URL/api/config"
```

Mở `$URL` trên trình duyệt và gửi một tin nhắn ngắn bằng Gemini. Hỏi về kho demo, chẳng
hạn “Nhân viên mới cần hoàn thành khóa học nào và trong thời hạn bao lâu?”. Tài liệu demo
được nạp vào RAG nhưng ẩn khỏi danh sách tệp cá nhân. Lần lập chỉ mục đầu có thể mất thêm
thời gian để tải model embedding và lập chỉ mục toàn bộ corpus. Tải lại trang để kiểm tra cuộc trò
chuyện còn được lưu. Mở một phiên trình duyệt khác để xác nhận phiên đó không xem được cuộc
trò chuyện của khách trước. Nếu đã cấu hình Tavily, thử một câu hỏi cần tìm kiếm web. Nếu
ứng dụng không khởi động hoặc yêu cầu bị lỗi, xem log bằng lệnh:

```bash
gcloud run services logs read agentic-assistant-demo --region asia-southeast1 --limit=50
```

Không dán database URL hay API key vào log hoặc tin nhắn hỗ trợ.

Container lắng nghe trên cổng `$PORT` do Cloud Run cung cấp. Hệ thống tệp trong container
chỉ là tạm thời; cuộc trò chuyện, hạn mức, metadata tài liệu và văn bản đã trích xuất được lưu ở
Cloud SQL nên còn tồn tại khi Cloud Run thay thế instance. File gốc tải lên và chỉ mục Chroma vẫn
có thể mất khi instance khởi động lại hoặc deploy revision mới.
