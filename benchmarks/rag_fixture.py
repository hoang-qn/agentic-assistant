"""Synthetic English documents and manually labeled bilingual retrieval questions.

All facts are fictional. Keep holdout questions out of prompt and threshold tuning.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from app.rag_eval import RetrievalCase

DOCUMENTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "a" * 32,
        "employee-handbook.pdf",
        "Annual leave: full-time employees receive 18 paid days per calendar year. "
        "Requests must be submitted at least three working days before leave starts. "
        "Up to five unused days may carry into the next year; the rest expire.",
        "Remote work: employees may work remotely two days each week with manager approval. "
        "They must connect through the company VPN and may not use shared public computers. "
        "The approved remote days are recorded in the team calendar.",
    ),
    (
        "b" * 32,
        "security-playbook.pdf",
        "A priority-one incident requires acknowledgement within 15 minutes. "
        "The responder notifies the security channel and starts an incident record. "
        "Customer data must never be pasted into public chat tools.",
        "Production secrets are stored in the managed vault and rotated every 90 days. "
        "When an employee leaves, their access is revoked within one hour. "
        "Incident responders must not place raw credentials in tickets.",
    ),
    (
        "c" * 32,
        "onboarding-guide.pdf",
        "On the first working day, IT delivers the laptop and enables multi-factor authentication. "
        "A team mentor is assigned before the new hire's first stand-up. "
        "The starter checklist is signed by the employee and manager.",
        "The onboarding review happens after 30 days and again after 60 days. "
        "A departing employee returns equipment by the final working day. "
        "Their application access is disabled within 24 hours after termination.",
    ),
    (
        "d" * 32,
        "travel-expenses.pdf",
        "The domestic meal allowance is 400,000 VND per day and the hotel cap is "
        "1,200,000 VND per night. An item above 200,000 VND needs an itemized receipt. "
        "Travelers book rail tickets through the company portal.",
        "Expense claims are submitted within ten calendar days after travel ends. "
        "Approved claims are paid on the 15th and 30th of each month. "
        "Foreign expenses use the bank exchange rate on the expense date.",
    ),
    (
        "e" * 32,
        "rag-design.pdf",
        "The document pipeline extracts text from PDF, DOCX, TXT and Markdown. "
        "Scanned pages and HEIC photos go through OCR. Text is split by heading and paragraph "
        "before a long section is divided at the 900-character target.",
        "Retrieval combines dense vectors with BM25, fuses rankings using RRF, and reranks "
        "the candidate passages. The answer uses at most five cited sources with page labels. "
        "When evidence is insufficient, the assistant must say so.",
    ),
    (
        "f" * 32,
        "deployment-runbook.pdf",
        "The demo runs on Cloud Run with one vCPU, four GiB of memory, maximum one instance, "
        "concurrency eight and a 300-second request timeout. Minimum instances is zero "
        "so the service can scale to zero between visits.",
        "Postgres history lives in Cloud SQL. Container-local uploads and the Chroma index are "
        "ephemeral across restarts. The Gemini API key is injected through Secret Manager "
        "and must never appear in browser JavaScript.",
    ),
)


@dataclass(frozen=True)
class LabeledQuestion:
    name: str
    query: str
    sources: tuple[tuple[str, int], ...]
    evidence: tuple[str, ...]
    category: str
    split: str


def _q(
    name: str, query: str, sources: str, evidence: str, category: str, split: str = "dev"
) -> LabeledQuestion:
    parsed = tuple(
        (letter * 32, int(page)) for letter, page in (part.split(":") for part in sources.split())
    )
    return LabeledQuestion(
        name, query, parsed, tuple(evidence.split("|")) if evidence else (), category, split
    )


QUESTIONS: tuple[LabeledQuestion, ...] = (
    # Two independent fact questions for every page.
    _q(
        "leave_days",
        "How many annual leave days does a full-time employee get?",
        "a:1",
        "18 paid days",
        "single",
    ),
    _q(
        "leave_notice",
        "How early must a leave request be submitted?",
        "a:1",
        "three working days",
        "single",
        "holdout",
    ),
    _q(
        "remote_frequency",
        "How many remote days are allowed each week?",
        "a:2",
        "two days",
        "single",
    ),
    _q("remote_security", "Which network must remote staff use?", "a:2", "company VPN", "single"),
    _q(
        "p1_ack", "What is the P1 incident acknowledgement deadline?", "b:1", "15 minutes", "single"
    ),
    _q(
        "p1_channel",
        "Where does a responder report a priority-one incident?",
        "b:1",
        "security channel",
        "single",
        "holdout",
    ),
    _q("secret_rotation", "How often are production secrets rotated?", "b:2", "90 days", "single"),
    _q("leaver_revoke", "How quickly is a leaver's access revoked?", "b:2", "one hour", "single"),
    _q(
        "first_laptop",
        "When does IT deliver a new hire's laptop?",
        "c:1",
        "first working day",
        "single",
    ),
    _q(
        "new_hire_mentor",
        "When is a team mentor assigned?",
        "c:1",
        "before the new hire's first stand-up",
        "single",
    ),
    _q(
        "review_schedule",
        "At which two milestones is onboarding reviewed?",
        "c:2",
        "30 days|60 days",
        "single",
    ),
    _q(
        "return_equipment",
        "When must departing staff return equipment?",
        "c:2",
        "final working day",
        "single",
    ),
    _q(
        "meal_allowance",
        "What is the daily domestic meal allowance?",
        "d:1",
        "400,000 VND",
        "single",
    ),
    _q("hotel_limit", "What is the nightly hotel cap?", "d:1", "1,200,000 VND", "single"),
    _q(
        "claim_deadline",
        "When must expense claims be submitted?",
        "d:2",
        "ten calendar days",
        "single",
        "holdout",
    ),
    _q("payment_dates", "On which dates are approved claims paid?", "d:2", "15th|30th", "single"),
    _q(
        "ocr_inputs",
        "Which two inputs specifically require OCR?",
        "e:1",
        "Scanned pages|HEIC photos",
        "single",
    ),
    _q(
        "chunk_target",
        "What target length is used to split long sections?",
        "e:1",
        "900-character",
        "single",
    ),
    _q("rank_fusion", "Which method fuses the retrieval rankings?", "e:2", "RRF", "single"),
    _q(
        "citation_cap",
        "How many cited sources can the answer use at most?",
        "e:2",
        "five cited sources",
        "single",
    ),
    _q("run_memory", "How much Cloud Run memory is allocated?", "f:1", "four GiB", "single"),
    _q(
        "run_concurrency",
        "What is the Cloud Run concurrency setting?",
        "f:1",
        "concurrency eight",
        "single",
    ),
    _q("history_database", "Where is conversation history stored?", "f:2", "Cloud SQL", "single"),
    _q(
        "key_storage",
        "How is the Gemini API key provided to the service?",
        "f:2",
        "Secret Manager",
        "single",
    ),
    # Additional independent fact checks to widen per-page coverage.
    _q(
        "leave_expiry",
        "What happens to unused leave beyond the carry-over limit?",
        "a:1",
        "expire",
        "single",
        "holdout",
    ),
    _q(
        "remote_approval",
        "Who must approve the weekly remote work arrangement?",
        "a:2",
        "manager approval",
        "single",
    ),
    _q(
        "remote_calendar",
        "Where are approved remote days recorded?",
        "a:2",
        "team calendar",
        "single",
    ),
    _q(
        "incident_record",
        "What record does the P1 responder start?",
        "b:1",
        "incident record",
        "single",
    ),
    _q(
        "ticket_credentials",
        "What must responders keep out of incident tickets?",
        "b:2",
        "raw credentials",
        "single",
        "holdout",
    ),
    _q(
        "access_revocation",
        "What access action is required when an employee leaves?",
        "b:2",
        "access is revoked",
        "single",
    ),
    _q(
        "starter_checklist",
        "Who signs the new-hire starter checklist?",
        "c:1",
        "employee and manager",
        "single",
    ),
    _q(
        "equipment_return",
        "What equipment action is required on an employee's last working day?",
        "c:2",
        "returns equipment",
        "single",
    ),
    _q(
        "rail_booking",
        "Where should domestic rail tickets be booked?",
        "d:1",
        "company portal",
        "single",
    ),
    _q(
        "foreign_expense_rate",
        "Which exchange rate applies to foreign expenses?",
        "d:2",
        "bank exchange rate",
        "single",
    ),
    _q(
        "docx_extraction",
        "Which office document format is supported by text extraction?",
        "e:1",
        "DOCX",
        "single",
    ),
    _q(
        "section_chunking",
        "What happens after a long section is identified?",
        "e:1",
        "900-character target",
        "single",
    ),
    _q(
        "reranking",
        "What happens to candidate passages after ranking fusion?",
        "e:2",
        "reranks",
        "single",
    ),
    _q(
        "insufficient_evidence",
        "How should the assistant respond when evidence is insufficient?",
        "e:2",
        "must say so",
        "single",
    ),
    _q(
        "run_min_instances",
        "What is the minimum Cloud Run instance count?",
        "f:1",
        "Minimum instances is zero",
        "single",
    ),
    _q(
        "index_persistence",
        "Does the Chroma index survive container restarts?",
        "f:2",
        "ephemeral across restarts",
        "single",
    ),
    # A correct answer needs evidence from more than one page or document.
    _q(
        "leave_remote",
        "Compare annual leave days with weekly remote days.",
        "a:1 a:2",
        "18 paid days|two days",
        "multi",
    ),
    _q(
        "remote_incident",
        "What VPN rule applies remotely and where is a P1 reported?",
        "a:2 b:1",
        "company VPN|security channel",
        "multi",
        "holdout",
    ),
    _q(
        "incident_secrets",
        "Give the P1 response deadline and secret rotation interval.",
        "b:1 b:2",
        "15 minutes|90 days",
        "multi",
    ),
    _q(
        "onboard_offboard",
        "What does IT do on day one and when is leaver access revoked?",
        "c:1 b:2",
        "first working day|one hour",
        "multi",
    ),
    _q(
        "mentor_review",
        "When is a mentor assigned and when are onboarding reviews?",
        "c:1 c:2",
        "first stand-up|30 days|60 days",
        "multi",
    ),
    _q(
        "travel_claim",
        "State the hotel cap and expense claim deadline.",
        "d:1 d:2",
        "1,200,000 VND|ten calendar days",
        "multi",
        "holdout",
    ),
    _q(
        "receipt_payment",
        "When is a receipt required and when are claims paid?",
        "d:1 d:2",
        "200,000 VND|15th|30th",
        "multi",
    ),
    _q(
        "ocr_retrieval",
        "How are scanned pages read and how are results fused?",
        "e:1 e:2",
        "OCR|RRF",
        "multi",
    ),
    _q(
        "rag_cloud",
        "What is the RAG chunk target and Cloud Run memory allocation?",
        "e:1 f:1",
        "900-character|four GiB",
        "multi",
    ),
    _q(
        "citation_storage",
        "What is the citation cap and where is history stored?",
        "e:2 f:2",
        "five cited sources|Cloud SQL",
        "multi",
        "holdout",
    ),
    _q(
        "timeout_ephemeral",
        "What is the request timeout and which indexed data is ephemeral?",
        "f:1 f:2",
        "300-second|Chroma index",
        "multi",
    ),
    _q(
        "security_browser",
        "What must not be pasted in public chat or exposed in browser JavaScript?",
        "b:1 f:2",
        "Customer data|Gemini API key",
        "multi",
    ),
    _q(
        "remote_leave_compare",
        "Compare the leave carry-over allowance with remote work frequency.",
        "a:1 a:2",
        "five unused days|two days",
        "multi",
        "holdout",
    ),
    _q(
        "secret_incident_compare",
        "Combine the P1 notification channel and the secret storage location.",
        "b:1 b:2",
        "security channel|managed vault",
        "multi",
    ),
    _q(
        "onboarding_review",
        "When is the laptop delivered and when is the first onboarding review?",
        "c:1 c:2",
        "first working day|30 days",
        "multi",
    ),
    _q(
        "travel_allowance_cloud",
        "State the daily meal allowance and Cloud Run memory allocation.",
        "d:1 f:1",
        "400,000 VND|four GiB",
        "multi",
    ),
    _q(
        "claims_history",
        "What is the expense claim deadline and where is conversation history stored?",
        "d:2 f:2",
        "ten calendar days|Cloud SQL",
        "multi",
        "holdout",
    ),
    _q(
        "rag_pipeline",
        "Which file formats are extracted directly and what search fusion is used?",
        "e:1 e:2",
        "PDF, DOCX, TXT and Markdown|RRF",
        "multi",
    ),
    _q(
        "deployment_storage",
        "What is the citation limit and does the Chroma index survive restarts?",
        "e:2 f:2",
        "five cited sources|ephemeral across restarts",
        "multi",
    ),
    _q(
        "security_timings",
        "State the P1 acknowledgement deadline and secret rotation interval.",
        "b:1 b:2",
        "15 minutes|90 days",
        "multi",
    ),
    # Vietnamese requests against the English corpus.
    _q(
        "vi_carry",
        "Được chuyển tối đa bao nhiêu ngày phép sang năm sau?",
        "a:1",
        "five unused days",
        "cross_language",
        "holdout",
    ),
    _q(
        "vi_public_computer",
        "Nhân viên làm từ xa có được dùng máy tính công cộng không?",
        "a:2",
        "may not use shared public computers",
        "cross_language",
    ),
    _q(
        "vi_customer_data",
        "Có được dán dữ liệu khách hàng vào chatbot công khai không?",
        "b:1",
        "must never be pasted",
        "cross_language",
    ),
    _q("vi_vault", "Mật khẩu production được cất ở đâu?", "b:2", "managed vault", "cross_language"),
    _q(
        "vi_mfa",
        "Ngày đầu nhân viên mới cần bật bảo mật nào?",
        "c:1",
        "multi-factor authentication",
        "cross_language",
        "holdout",
    ),
    _q(
        "vi_termination",
        "Sau khi nghỉ việc bao lâu thì tắt quyền ứng dụng?",
        "c:2",
        "within 24 hours",
        "cross_language",
    ),
    _q(
        "vi_receipt",
        "Khoản chi bao nhiêu thì cần hóa đơn chi tiết?",
        "d:1",
        "above 200,000 VND",
        "cross_language",
    ),
    _q(
        "vi_forex",
        "Chi phí ngoại tệ dùng tỷ giá ngày nào?",
        "d:2",
        "expense date",
        "cross_language",
    ),
    _q(
        "vi_heading",
        "Tài liệu được chia đoạn theo cấu trúc nào trước?",
        "e:1",
        "heading and paragraph",
        "cross_language",
    ),
    _q(
        "vi_no_evidence",
        "Nếu bằng chứng không đủ thì bot phải làm gì?",
        "e:2",
        "say so",
        "cross_language",
    ),
    _q(
        "vi_scale_zero",
        "Không có người truy cập thì dịch vụ có thể về mấy instance?",
        "f:1",
        "scale to zero",
        "cross_language",
    ),
    _q(
        "vi_upload_persistence",
        "File tải lên trong container có bền qua lần restart không?",
        "f:2",
        "ephemeral across restarts",
        "cross_language",
        "holdout",
    ),
    _q(
        "vi_unused_leave",
        "Ngày phép chưa dùng quá mức được chuyển tiếp thì xử lý thế nào?",
        "a:1",
        "the rest expire",
        "cross_language",
        "holdout",
    ),
    _q(
        "vi_remote_calendar",
        "Ngày làm việc từ xa đã duyệt được ghi ở đâu?",
        "a:2",
        "team calendar",
        "cross_language",
    ),
    _q(
        "vi_incident_ticket",
        "Người xử lý sự cố không được ghi gì vào ticket?",
        "b:2",
        "raw credentials",
        "cross_language",
    ),
    _q(
        "vi_checklist_sign",
        "Ai cần ký vào danh sách kiểm tra nhân viên mới?",
        "c:1",
        "employee and manager",
        "cross_language",
    ),
    _q(
        "vi_rail_booking",
        "Vé tàu công tác nội địa phải đặt ở đâu?",
        "d:1",
        "company portal",
        "cross_language",
        "holdout",
    ),
    _q(
        "vi_long_section",
        "Khi một mục dài quá thì quy trình chia nhỏ tiếp theo là gì?",
        "e:1",
        "900-character target",
        "cross_language",
    ),
    _q(
        "vi_reranker",
        "Sau khi hợp nhất thứ hạng, hệ thống làm gì với các đoạn ứng viên?",
        "e:2",
        "reranks",
        "cross_language",
    ),
    _q(
        "vi_min_instances",
        "Cloud Run có thể giảm xuống bao nhiêu instance khi vắng người dùng?",
        "f:1",
        "scale to zero",
        "cross_language",
    ),
    # Explicitly absent facts. These must remain unanswerable from the corpus.
    _q("no_salary", "What is the CEO's annual salary?", "", "", "unanswerable", "holdout"),
    _q("no_office", "What is the office street address?", "", "", "unanswerable"),
    _q("no_parental", "How many weeks of parental leave are offered?", "", "", "unanswerable"),
    _q("no_cloud_cost", "What is the monthly Cloud Run bill in USD?", "", "", "unanswerable"),
    _q(
        "no_accuracy",
        "What accuracy score did the RAG system achieve last month?",
        "",
        "",
        "unanswerable",
        "holdout",
    ),
    _q(
        "no_receipt_id", "What is the receipt number for the hotel booking?", "", "", "unanswerable"
    ),
    _q("no_ocr_vendor", "Which company created the OCR engine?", "", "", "unanswerable"),
    _q("no_train_date", "When was the embedding model trained?", "", "", "unanswerable"),
    _q("no_ip", "What public IP address does Cloud Run use?", "", "", "unanswerable"),
    _q("no_insurance", "Which insurer provides employee health coverage?", "", "", "unanswerable"),
    _q("no_airfare", "What is the maximum airfare allowance?", "", "", "unanswerable"),
    _q(
        "no_manager",
        "Who is the manager who approves remote work?",
        "",
        "",
        "unanswerable",
        "holdout",
    ),
    _q(
        "no_bonus",
        "What annual performance bonus is guaranteed?",
        "",
        "",
        "unanswerable",
        "holdout",
    ),
    _q("no_phone", "What is the IT help desk phone number?", "", "", "unanswerable"),
    _q("no_retirement", "At what age can employees retire?", "", "", "unanswerable"),
    _q("no_medical", "What is the maximum medical reimbursement?", "", "", "unanswerable"),
    _q("no_gpu", "Which GPU model runs the production service?", "", "", "unanswerable", "holdout"),
    _q(
        "no_embedding_score",
        "What is the exact embedding similarity for each page?",
        "",
        "",
        "unanswerable",
    ),
    _q("no_admin_email", "What is the administrator's email address?", "", "", "unanswerable"),
    _q(
        "no_vacation_calendar",
        "Which public holidays are observed next year?",
        "",
        "",
        "unanswerable",
    ),
)


def validate_fixture() -> dict[str, Any]:
    """Fail before scoring if a label cannot be justified by its cited pages."""
    pages = {
        (doc_id, page): text
        for doc_id, _, *texts in DOCUMENTS
        for page, text in enumerate(texts, start=1)
    }
    if len(pages) != len(DOCUMENTS) * 2:
        raise ValueError("Duplicate document IDs or missing pages")
    names = set()
    queries = set()
    counts: Counter[str] = Counter()
    for question in QUESTIONS:
        if question.name in names or question.query.casefold() in queries:
            raise ValueError(f"Duplicate benchmark case: {question.name}")
        names.add(question.name)
        queries.add(question.query.casefold())
        counts[question.category] += 1
        if question.split not in {"dev", "holdout"}:
            raise ValueError(f"Invalid split: {question.name}")
        if question.category == "unanswerable":
            if question.sources or question.evidence:
                raise ValueError(f"Negative case has an answer label: {question.name}")
            continue
        if question.category == "multi" and len(question.sources) < 2:
            raise ValueError(f"Multi-source case has fewer than two sources: {question.name}")
        if question.category in {"single", "cross_language"} and len(question.sources) != 1:
            raise ValueError(f"Single-source case has multiple sources: {question.name}")
        if not question.sources or not question.evidence:
            raise ValueError(f"Positive case has no evidence: {question.name}")
        if len(set(question.sources)) != len(question.sources) or any(
            not phrase.strip() for phrase in question.evidence
        ):
            raise ValueError(f"Duplicate source or blank evidence: {question.name}")
        if any(source not in pages for source in question.sources):
            raise ValueError(f"Unknown page label: {question.name}")
        cited_text = "\n".join(pages[source] for source in question.sources).casefold()
        if any(phrase.casefold() not in cited_text for phrase in question.evidence):
            raise ValueError(f"Evidence absent from cited pages: {question.name}")
        if any(
            not any(phrase.casefold() in pages[source].casefold() for phrase in question.evidence)
            for source in question.sources
        ):
            raise ValueError(f"Cited page has no supporting evidence: {question.name}")
    expected = {"single": 40, "multi": 20, "cross_language": 20, "unanswerable": 20}
    if dict(counts) != expected:
        raise ValueError(f"Benchmark coverage changed: {dict(counts)}")
    for category, minimum_per_page, maximum_per_page in (
        ("single", 3, 4),
        ("cross_language", 1, 3),
    ):
        page_coverage = Counter(q.sources[0] for q in QUESTIONS if q.category == category)
        if any(not minimum_per_page <= page_coverage[page] <= maximum_per_page for page in pages):
            raise ValueError(f"Uneven {category} coverage across pages")
    holdout = Counter(q.category for q in QUESTIONS if q.split == "holdout")
    if dict(holdout) != {category: 5 for category in expected}:
        raise ValueError(f"Holdout must contain five questions per category: {dict(holdout)}")
    content = json.dumps(
        {"documents": DOCUMENTS, "questions": [asdict(q) for q in QUESTIONS]},
        ensure_ascii=False,
        sort_keys=True,
    )
    return {
        "dataset_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "case_count": len(QUESTIONS),
        "document_count": len(DOCUMENTS),
        "page_count": len(pages),
        "categories": dict(counts),
        "holdout_count": sum(holdout.values()),
        "holdout_categories": dict(holdout),
    }


def evaluation_documents() -> list[dict[str, Any]]:
    validate_fixture()
    return [
        {
            "id": doc_id,
            "filename": filename,
            "page_count": 2,
            "pages": [{"page": page, "text": text} for page, text in enumerate(texts, 1)],
        }
        for doc_id, filename, *texts in DOCUMENTS
    ]


def evaluation_cases(split: str = "all") -> list[RetrievalCase]:
    validate_fixture()
    if split not in {"all", "dev", "holdout"}:
        raise ValueError("split must be all, dev, or holdout")
    return [
        RetrievalCase(q.name, q.query, frozenset(q.sources), q.evidence, q.category)
        for q in QUESTIONS
        if split == "all" or q.split == split
    ]
