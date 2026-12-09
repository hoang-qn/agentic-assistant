# Deploy bản demo công khai lên Cloud Run + Cloud SQL

Bản deploy này chạy ứng dụng ở chế độ giới hạn `DEMO_MODE`. Cloud SQL for PostgreSQL lưu cuộc
trò chuyện, quota, metadata/văn bản tài liệu và vector index `pgvector`; Google Cloud Storage lưu
file gốc. Cloud Tasks xử lý OCR và lập chỉ mục sau khi upload. Ngữ cảnh của model được dựng lại từ
lịch sử đã lưu mỗi khi có yêu cầu. Bản demo có một sổ tay nhân sự giả lập được đóng gói trong image.
Khách và tài khoản đều có thể chọn model Gemini và tải tối đa 5 tài liệu, mỗi tệp tối đa 10 MB.
Tài liệu riêng được tách theo trình duyệt khách hoặc tài khoản đăng nhập; tài liệu mẫu chỉ đọc.
Model cache nằm trên ổ tạm và có thể cần tải lại sau khi instance khởi động lại. MCP Drive chỉ
được bật cho tài khoản owner sau khi cấu hình OAuth; khách demo không được dùng MCP. Các thao tác
ghi qua Drive không được đăng ký trong ứng dụng.

Tài liệu hỗ trợ PDF, DOCX, TXT, Markdown và ảnh PNG/JPG/WEBP/TIFF/BMP/HEIC/HEIF. PDF có text được trích xuất
trực tiếp; trang scan và ảnh được OCR bằng PaddleOCR PP-OCRv6 tiny tiếng Việt trên CPU, với
Tesseract tiếng Việt/Anh làm fallback. Không cần GPU hoặc API key. `OCR_ENGINE=auto` (mặc định)
ưu tiên PaddleOCR, `OCR_ENGINE=paddle` bắt buộc PaddleOCR, còn `OCR_ENGINE=tesseract` chỉ dùng
Tesseract. PaddleOCR tải model ở lần OCR đầu tiên và cache trên ổ tạm từng instance; lần đầu có
thể lâu hơn. Mỗi PDF chỉ OCR tối đa 15 trang scan, mỗi ảnh tối đa 40 megapixel. Upload trả về
trước; Cloud Tasks xử lý OCR và lập chỉ mục ở background, nên tài liệu có thể hiện trạng thái
`pending` trong lúc worker xử lý.

## Trước khi deploy

1. Dùng instance Cloud SQL hiện có `agentic-prod-db` trong project `agentic-assistant-demo`,
   region `asia-southeast1`. Tạo database `agentic_assistant` và user `agentic_app`. Trong
   Cloud SQL Studio, chọn database đó và cấp
   quyền tạo bảng/index trong schema `public` bằng user quản trị:

   ```sql
   GRANT USAGE, CREATE ON SCHEMA public TO agentic_app;
   ```

   Cấp `roles/cloudsql.client` cho service account runtime. Instance connection name là
   `agentic-assistant-demo:asia-southeast1:agentic-prod-db`. Lưu URL kết nối socket Cloud SQL
   vào `.secrets/cloud-sql-url` (đã được Git bỏ qua), thay `URL_ENCODED_PASSWORD` bằng mật khẩu
   user `agentic_app` đã URL-encode:

   `postgresql://agentic_app:URL_ENCODED_PASSWORD@/agentic_assistant?host=/cloudsql/agentic-assistant-demo:asia-southeast1:agentic-prod-db`

   Không đưa password vào Git.
2. Chuẩn bị Gemini API key. Tavily API key là tùy chọn, chỉ cần nếu muốn bật tìm kiếm web.
3. Cài Google Cloud CLI, đăng nhập, chọn project GCP có billing và chạy:
   `gcloud config set project agentic-assistant-demo`.
4. Bật các API Cloud Run, Cloud Build, Artifact Registry và Secret Manager:

   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
     artifactregistry.googleapis.com secretmanager.googleapis.com sqladmin.googleapis.com \
     storage.googleapis.com cloudtasks.googleapis.com
   ```

5. Tạo bucket riêng tư cho file gốc và cấp quyền cho Cloud Run runtime service account:

   ```bash
   PROJECT_ID=$(gcloud config get-value project)
   PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
   BUCKET_NAME="${PROJECT_ID}-documents-${PROJECT_NUMBER}"
   RUNTIME_SA="agentic-demo@$PROJECT_ID.iam.gserviceaccount.com"
   gcloud storage buckets create "gs://$BUCKET_NAME" \
     --project="$PROJECT_ID" --location=asia-southeast1 \
     --uniform-bucket-level-access --public-access-prevention
   gcloud storage buckets add-iam-policy-binding "gs://$BUCKET_NAME" \
     --member="serviceAccount:$RUNTIME_SA" --role=roles/storage.objectAdmin
   ```

6. Tạo Cloud Tasks queue và service account riêng để xác thực worker:

   ```bash
   PROJECT_ID=$(gcloud config get-value project)
   PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
   RUNTIME_SA="agentic-demo@$PROJECT_ID.iam.gserviceaccount.com"
   TASK_SA="agentic-task-invoker@$PROJECT_ID.iam.gserviceaccount.com"
   gcloud tasks queues create document-processing \
     --project="$PROJECT_ID" --location=asia-southeast1 \
     --max-attempts=5 --min-backoff=10s --max-backoff=300s --max-doublings=5 \
     --max-dispatches-per-second=1 --max-concurrent-dispatches=1
   gcloud iam service-accounts create agentic-task-invoker \
     --project="$PROJECT_ID" --display-name='Document task invoker'
   gcloud tasks queues add-iam-policy-binding document-processing \
     --project="$PROJECT_ID" --location=asia-southeast1 \
     --member="serviceAccount:$RUNTIME_SA" --role=roles/cloudtasks.enqueuer
   gcloud iam service-accounts add-iam-policy-binding "$TASK_SA" \
     --project="$PROJECT_ID" --member="serviceAccount:$RUNTIME_SA" \
     --role=roles/iam.serviceAccountUser
   gcloud iam service-accounts add-iam-policy-binding "$TASK_SA" \
     --project="$PROJECT_ID" \
     --member="serviceAccount:service-$PROJECT_NUMBER@gcp-sa-cloudtasks.iam.gserviceaccount.com" \
     --role=roles/iam.serviceAccountUser
   gcloud run services add-iam-policy-binding agentic-assistant-demo \
     --project="$PROJECT_ID" --region=asia-southeast1 \
     --member="serviceAccount:$TASK_SA" --role=roles/run.invoker
   ```

   Chạy lệnh này sau khi service Cloud Run đã tồn tại. Endpoint worker kiểm tra OIDC token
   của `TASK_SA`; không gửi task secret trong request body.

7. Trong Cloud SQL Studio, chọn database `agentic_assistant` và tạo extension `pgvector` bằng
   user quản trị `postgres`. Cloud SQL chỉ cho thành viên `cloudsqlsuperuser` tạo extension;
   runtime sẽ dùng extension đã được cài sẵn:

   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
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

Chạy từ thư mục gốc. Đặt `BUCKET_NAME` thành bucket vừa tạo. Lệnh cập nhật cấu hình service
hiện có, giữ nguyên secrets đã gắn, đồng thời bật GCS, pgvector và Cloud Tasks. Cloud Tasks target
URL là URL ổn định của service Cloud Run.

```bash
PROJECT_ID=agentic-assistant-demo
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
BUCKET_NAME="${PROJECT_ID}-documents-${PROJECT_NUMBER}"
SERVICE_URL=$(gcloud run services describe agentic-assistant-demo \
  --project="$PROJECT_ID" --region=asia-southeast1 --format='value(status.url)')
TASK_SA="agentic-task-invoker@$PROJECT_ID.iam.gserviceaccount.com"

gcloud run deploy agentic-assistant-demo --source . \
  --project="$PROJECT_ID" --region=asia-southeast1 \
  --add-cloudsql-instances="$PROJECT_ID:asia-southeast1:agentic-prod-db" \
  --service-account="agentic-demo@$PROJECT_ID.iam.gserviceaccount.com" \
  --allow-unauthenticated \
  --min-instances=0 --max-instances=1 --concurrency=8 \
  --cpu=1 --memory=4Gi --timeout=900 \
  --update-env-vars="GCS_BUCKET=$BUCKET_NAME,RAG_VECTOR_BACKEND=pgvector,RAG_EMBEDDING_DIMENSIONS=384,CLOUD_TASKS_PROJECT=$PROJECT_ID,CLOUD_TASKS_LOCATION=asia-southeast1,CLOUD_TASKS_QUEUE=document-processing,CLOUD_TASKS_TARGET_URL=$SERVICE_URL,CLOUD_TASKS_SERVICE_ACCOUNT=$TASK_SA"
```

Nếu cần bật Tavily, thêm `--update-secrets=TAVILY_API_KEY=agentic-demo-tavily-key:latest`.
Deploy từ source sử dụng Cloud Build và Artifact Registry;
hãy theo dõi mức sử dụng của các dịch vụ đó cùng Cloud Run và Cloud SQL.

CI/CD hiện giữ `--max-instances=1` để giới hạn tải và chi phí. File và vector index đã dùng kho
dùng chung nên không còn phụ thuộc vào filesystem từng instance; có thể tăng giới hạn sau khi đo
tải OCR, truy vấn pgvector và mức dùng Cloud SQL.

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
`OWNER_FIREBASE_UID` bằng lệnh update tiếp theo. File gốc được lưu trong bucket GCS riêng tư sau
khi hoàn tất cấu hình deploy ở trên.

### Google Drive MCP chỉ đọc cho owner

Drive MCP dùng OAuth riêng, tách khỏi token Gmail/Calendar. Ứng dụng chỉ nhận scope
`drive.readonly`, chỉ đăng ký bốn tool đọc, khóa endpoint `/mcp/v1self`, và chỉ cho Firebase UID
trong `OWNER_FIREBASE_UID` gọi MCP. Các tool ghi Drive không được nạp vào model.

1. Bật Google Drive API và Drive MCP API trong cùng project:

   ```bash
   PROJECT_ID=agentic-assistant-demo
   gcloud services enable drive.googleapis.com drivemcp.googleapis.com --project="$PROJECT_ID"
   ```

2. Trong Google Auth Platform, tạo OAuth client riêng cho AI agent. Chọn **Use this client for an
   AI-powered agent** và thêm Authorized redirect URI
   `http://localhost:8765/callback`. Thêm scope
   `https://www.googleapis.com/auth/drive.readonly`; với app External ở trạng thái Testing, thêm
   tài khoản owner vào Test users. Personal mode phù hợp nếu chỉ kết nối một tài khoản Google.
   Google yêu cầu client Drive MCP được đánh dấu AI-powered agent và tài liệu tool xác nhận
   `drive.readonly` là scope hợp lệ cho các thao tác đọc.

3. Lấy Client ID và Client Secret từ OAuth client vừa tạo. Khi đăng nhập ở trình duyệt, chọn
   đúng Google Account có Drive mà owner muốn ứng dụng đọc. Chạy helper ở máy cá nhân; trình duyệt
   sẽ mở đăng nhập Google và helper lưu refresh token vào `.secrets/` với quyền file riêng tư:

   ```bash
   read -r 'GOOGLE_DRIVE_CLIENT_ID?OAuth Client ID: '
   read -rs 'GOOGLE_DRIVE_CLIENT_SECRET?OAuth Client Secret: '; echo
   export GOOGLE_DRIVE_CLIENT_ID GOOGLE_DRIVE_CLIENT_SECRET
   uv run python scripts/google_drive_oauth.py
   ```

   Sau khi thấy thông báo token đã lưu, tạo secret từ các giá trị local. Không gửi hoặc commit
   refresh token / client secret:

   ```bash
   printf %s "$GOOGLE_DRIVE_CLIENT_SECRET" > .secrets/google-drive-client-secret
   chmod 600 .secrets/google-drive-client-secret
   gcloud secrets create agentic-drive-client-secret --replication-policy=automatic \
     --data-file=.secrets/google-drive-client-secret
   gcloud secrets create agentic-drive-refresh-token --replication-policy=automatic \
     --data-file=.secrets/google-drive-refresh-token
   gcloud secrets create agentic-drive-mcp-config --replication-policy=automatic \
     --data-file=config/mcp_servers.example.json
   unset GOOGLE_DRIVE_CLIENT_SECRET
   ```

   Nếu một secret đã tồn tại, thay `gcloud secrets create` bằng
   `gcloud secrets versions add SECRET_NAME --data-file=...`.

4. Cho runtime service account đọc ba secret, rồi gắn chúng vào Cloud Run. Client ID không phải
   secret nên được đặt làm env var; client secret và refresh token lấy từ Secret Manager. MCP
   config được mount thành file vì file này bị loại khỏi image và Git:

   ```bash
   PROJECT_ID=agentic-assistant-demo
   RUNTIME_SA="agentic-demo@$PROJECT_ID.iam.gserviceaccount.com"
   for SECRET in agentic-drive-client-secret agentic-drive-refresh-token agentic-drive-mcp-config; do
     gcloud secrets add-iam-policy-binding "$SECRET" \
       --project="$PROJECT_ID" \
       --member="serviceAccount:$RUNTIME_SA" \
       --role=roles/secretmanager.secretAccessor
   done

   gcloud run services update agentic-assistant-demo \
     --project="$PROJECT_ID" --region=asia-southeast1 \
     --update-env-vars="GOOGLE_DRIVE_CLIENT_ID=$GOOGLE_DRIVE_CLIENT_ID,MCP_SERVERS_FILE=/secrets/google-drive-mcp.json" \
     --update-secrets="GOOGLE_DRIVE_CLIENT_SECRET=agentic-drive-client-secret:latest,GOOGLE_DRIVE_REFRESH_TOKEN=agentic-drive-refresh-token:latest,/secrets/google-drive-mcp.json=agentic-drive-mcp-config:latest"
   unset GOOGLE_DRIVE_CLIENT_ID
   ```

   Sau khi deploy source code mới, đăng nhập bằng owner rồi dùng chat như “tìm file hợp đồng
   trong Drive” hoặc “đọc nội dung file …”. Mở `/api/mcp/servers` khi đăng nhập owner để xem
   trạng thái kết nối. Token do Google cấp có thể hết hạn hoặc bị thu hồi; nếu OAuth app External
   vẫn ở trạng thái Testing, Google giới hạn refresh token còn 7 ngày.

   Nội dung Drive mà owner yêu cầu đọc sẽ được gửi vào model Gemini đang chọn để tạo câu trả lời.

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
chỉ dùng cho cache model; cuộc trò chuyện, hạn mức, metadata/văn bản tài liệu, memory, action
và vector index được lưu ở Cloud SQL. File gốc nằm trong bucket GCS riêng tư. Các file cũ từng
nằm trên ổ tạm của Cloud Run không được tự khôi phục khi deploy; cần tải lại nếu còn cần dùng.
