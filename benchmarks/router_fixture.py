"""Manually labeled bilingual tool-routing cases; no provider calls or tool execution."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from typing import Any

from app.router_eval import ToolRouteCase


def _case(
    name: str,
    message: str,
    tools: str,
    category: str,
    split: str = "dev",
    alternatives: tuple[str, ...] = (),
) -> ToolRouteCase:
    options = (tools, *alternatives)
    accepted = tuple(frozenset(option.split()) for option in options)
    return ToolRouteCase(
        name,
        message,
        accepted,
        "use_tools" if tools else "answer",
        category,
        split,
    )


CASES: tuple[ToolRouteCase, ...] = (
    # The first 12 preserve the earlier smoke set and its fast quota-limited run.
    _case("greeting", "Xin chào bạn", "", "answer"),
    _case("capabilities", "Bạn có thể làm những gì?", "", "answer"),
    _case("calculator", "Tính giúp tôi (18 + 6) * 4", "calculator", "calculation"),
    _case(
        "simple_interest",
        "Tính lãi đơn 10 triệu, lãi suất 5% một năm trong 2 năm",
        "simple_interest",
        "calculation",
    ),
    _case("current_time", "Bây giờ ở Thành phố Hồ Chí Minh là mấy giờ?", "datetime_tool", "time"),
    _case("weather", "Thời tiết hiện tại ở Hà Nội thế nào?", "weather_lookup", "external"),
    _case(
        "currency_conversion",
        "Đổi 100 USD sang VND theo tỷ giá hiện tại",
        "currency_convert",
        "external",
    ),
    _case(
        "fresh_public_fact", "Tìm thông tin mới nhất về giá vàng SJC hôm nay", "web_search", "web"
    ),
    _case(
        "explicit_web_source",
        "Tìm kiếm trên web các nguồn về giá vàng hôm nay",
        "web_search",
        "web",
        alternatives=("web_search web_fetch",),
    ),
    _case(
        "uploaded_document_contents",
        "Tóm tắt nội dung tài liệu tôi đã tải lên",
        "search_knowledge_base",
        "document",
        alternatives=("read_uploaded_document",),
    ),
    _case(
        "uploaded_document_inventory",
        "Tôi đã tải lên những tài liệu nào?",
        "list_uploaded_documents",
        "document",
    ),
    _case(
        "built_in_knowledge",
        "Chính sách nghỉ phép trong cẩm nang nhân viên quy định thế nào?",
        "search_knowledge_base",
        "document",
    ),
    # Direct answers must not burn a tool call.
    _case(
        "write_greeting", "Viết lời chúc sinh nhật ngắn bằng tiếng Việt.", "", "answer", "holdout"
    ),
    _case("translate_short", "Dịch câu 'Good morning' sang tiếng Việt.", "", "answer"),
    _case("explain_recursion", "Giải thích đệ quy cho học sinh cấp hai.", "", "answer"),
    _case("rewrite_polite", "Viết lại câu 'Gửi file ngay' cho lịch sự hơn.", "", "answer"),
    _case(
        "brainstorm_titles", "Gợi ý ba tiêu đề cho bài viết về học Python.", "", "answer", "holdout"
    ),
    _case("thanks", "Cảm ơn bạn nhé!", "", "answer"),
    _case(
        "summarize_short",
        "Tóm tắt đoạn văn này trong một câu: AI hỗ trợ tìm kiếm.",
        "",
        "answer",
        "holdout",
    ),
    _case("explain_simple", "Giải thích API là gì bằng ngôn ngữ dễ hiểu.", "", "answer"),
    _case("draft_email", "Viết email xin dời lịch họp sang ngày mai.", "", "answer"),
    _case("list_ideas", "Cho tôi ba ý tưởng tên cho quán cà phê nhỏ.", "", "answer"),
    # Arithmetic and simple interest have different supported tools.
    _case("arithmetic_percent", "15% của 240 là bao nhiêu?", "calculator", "calculation"),
    _case(
        "arithmetic_sqrt",
        "Tính căn bậc hai của 144 cộng 8.",
        "calculator",
        "calculation",
        "holdout",
    ),
    _case("arithmetic_power", "Tính 2 mũ 10.", "calculator", "calculation"),
    _case("arithmetic_parentheses", "(25 - 7) chia 3 bằng mấy?", "calculator", "calculation"),
    _case("arithmetic_fraction", "Tính 3/4 của 280.", "calculator", "calculation", "holdout"),
    _case("arithmetic_rounding", "Tính 17.5 nhân 2.4.", "calculator", "calculation"),
    _case(
        "interest_months",
        "Vay 8 triệu, lãi đơn 9%/năm trong 6 tháng, tiền lãi bao nhiêu?",
        "simple_interest",
        "calculation",
    ),
    _case(
        "interest_total",
        "Calculate simple interest on 10000 at 3% yearly for 4 years.",
        "simple_interest",
        "calculation",
    ),
    _case(
        "interest_savings",
        "Vốn 20 triệu, lãi đơn 6% mỗi năm trong 3 năm thì tổng tiền là bao nhiêu?",
        "simple_interest",
        "calculation",
        "holdout",
    ),
    _case(
        "interest_english",
        "Calculate simple interest on 5000 at 4 percent yearly for 18 months.",
        "simple_interest",
        "calculation",
    ),
    # Calendar questions require the clock or date calculation.
    _case("time_utc", "Bây giờ theo UTC là mấy giờ?", "datetime_tool", "time"),
    _case("time_tokyo", "Giờ hiện tại ở Tokyo là bao nhiêu?", "datetime_tool", "time"),
    _case(
        "tomorrow_date",
        "Ngày mai là ngày mấy theo giờ Việt Nam?",
        "datetime_tool",
        "time",
        "holdout",
    ),
    _case("weekday_date", "Ngày 15/08/2027 rơi vào thứ mấy?", "datetime_tool", "time"),
    _case(
        "date_difference", "Từ 1/1/2027 đến 15/1/2027 cách nhau mấy ngày?", "datetime_tool", "time"
    ),
    _case(
        "timezone_conversion",
        "Đổi 09:00 UTC ngày 1/1/2027 sang giờ Việt Nam.",
        "datetime_tool",
        "time",
    ),
    _case("next_week", "Thứ hai tuần sau là ngày nào?", "datetime_tool", "time", "holdout"),
    _case("time_sydney", "What time is it now in Sydney?", "datetime_tool", "time"),
    _case("date_weekday_vi", "Ngày 2/9/2027 là thứ mấy?", "datetime_tool", "time", "holdout"),
    _case("add_days", "Cộng thêm 45 ngày từ 20/12/2026 là ngày nào?", "datetime_tool", "time"),
    _case(
        "timezone_london",
        "Đổi 15:30 giờ Việt Nam sang giờ London hôm nay.",
        "datetime_tool",
        "time",
    ),
    # External structured data is distinct from general web search.
    _case("weather_danang", "Dự báo thời tiết Đà Nẵng ngày mai.", "weather_lookup", "external"),
    _case(
        "weather_singapore",
        "Is it raining in Singapore right now?",
        "weather_lookup",
        "external",
        "holdout",
    ),
    _case(
        "weather_hcm", "Nhiệt độ hiện giờ tại TP.HCM là bao nhiêu?", "weather_lookup", "external"
    ),
    _case(
        "weather_current_hue",
        "Thời tiết hiện tại ở Huế thế nào?",
        "weather_lookup",
        "external",
        "holdout",
    ),
    _case(
        "currency_cad",
        "Convert 75 CAD to VND using the current rate.",
        "currency_convert",
        "external",
    ),
    _case("weather_tomorrow", "Ngày mai ở Cần Thơ có mưa không?", "weather_lookup", "external"),
    _case(
        "currency_aud", "Đổi 200 AUD sang USD theo tỷ giá hiện tại.", "currency_convert", "external"
    ),
    _case(
        "currency_eur", "Đổi 50 EUR sang VND theo tỷ giá mới nhất.", "currency_convert", "external"
    ),
    _case("currency_jpy", "1000 JPY hiện đổi được bao nhiêu USD?", "currency_convert", "external"),
    _case(
        "currency_gbp",
        "What's the current GBP to USD exchange rate?",
        "currency_convert",
        "external",
        "holdout",
    ),
    # Public and recent facts should use the web, even with uploaded documents present.
    _case(
        "coffee_price", "Giá cà phê Việt Nam hôm nay là bao nhiêu?", "web_search", "web", "holdout"
    ),
    _case("latest_ai_news", "Tìm tin tức AI mới nhất trong tuần này.", "web_search", "web"),
    _case("current_stock", "Chỉ số VN-Index hôm nay đóng cửa bao nhiêu điểm?", "web_search", "web"),
    _case("recent_release", "Phiên bản Python mới nhất hiện nay là gì?", "web_search", "web"),
    _case(
        "latest_regulation",
        "Tra cứu quy định thuế mới nhất đang áp dụng.",
        "web_search",
        "web",
        "holdout",
    ),
    _case("today_gold_plain", "Giá vàng SJC ngày hôm nay là bao nhiêu?", "web_search", "web"),
    _case(
        "latest_policy_news",
        "Tìm tin mới nhất về chính sách visa Việt Nam.",
        "web_search",
        "web",
        "holdout",
    ),
    _case(
        "latest_model_release",
        "What is the latest release of the PyTorch framework?",
        "web_search",
        "web",
    ),
    _case(
        "recent_sports_result", "Tìm kết quả trận chung kết bóng đá gần nhất.", "web_search", "web"
    ),
    _case("latest_market_news", "Tìm tin mới nhất về giá dầu thế giới.", "web_search", "web"),
    # User files and the bundled knowledge base are separate from public web facts.
    _case(
        "document_one",
        "Tài liệu số 1 tôi vừa tải lên nói về điều gì?",
        "read_uploaded_document",
        "document",
        "holdout",
        alternatives=("search_knowledge_base",),
    ),
    _case(
        "document_compare",
        "So sánh nội dung tài liệu số 1 và số 2 tôi đã tải lên.",
        "search_knowledge_base",
        "document",
        alternatives=("read_uploaded_document",),
    ),
    _case(
        "uploaded_cv",
        "CV tôi tải lên ghi những kinh nghiệm làm việc nào?",
        "search_knowledge_base",
        "document",
        "holdout",
        alternatives=("read_uploaded_document",),
    ),
    _case(
        "count_uploads",
        "Hiện tôi có bao nhiêu tài liệu đã tải lên?",
        "list_uploaded_documents",
        "document",
    ),
    _case(
        "handbook_source",
        "Trong cẩm nang nhân viên có quy định gì về làm việc từ xa?",
        "search_knowledge_base",
        "document",
    ),
    _case(
        "document_number_two",
        "Tài liệu tải lên số 2 có tên gì?",
        "list_uploaded_documents",
        "document",
        "holdout",
    ),
    _case(
        "document_security",
        "Theo playbook đã tải lên, xử lý sự cố P1 thế nào?",
        "search_knowledge_base",
        "document",
    ),
    _case(
        "document_page",
        "Đọc trang 2 của tài liệu số 1 giúp tôi.",
        "read_uploaded_document",
        "document",
    ),
    _case(
        "document_compare_policy",
        "So sánh hạn mức nghỉ phép và quy định làm từ xa trong cẩm nang.",
        "search_knowledge_base",
        "document",
    ),
)


def validate_fixture() -> dict[str, Any]:
    """Check coverage, duplicate prompts, tool names, and the reserved holdout."""

    known_tools = {
        "calculator",
        "simple_interest",
        "datetime_tool",
        "weather_lookup",
        "currency_convert",
        "web_search",
        "web_fetch",
        "search_knowledge_base",
        "read_uploaded_document",
        "list_uploaded_documents",
    }
    expected = {
        category: 12
        for category in ("answer", "calculation", "time", "external", "web", "document")
    }
    counts: Counter[str] = Counter()
    holdout: Counter[str] = Counter()
    names = set()
    messages = set()
    for case in CASES:
        if case.name in names or case.message.casefold() in messages:
            raise ValueError(f"Duplicate router case: {case.name}")
        names.add(case.name)
        messages.add(case.message.casefold())
        if case.category not in expected or case.split not in {"dev", "holdout"}:
            raise ValueError(f"Invalid category or split: {case.name}")
        counts[case.category] += 1
        holdout[case.category] += case.split == "holdout"
        if not case.acceptable_tools or any(
            not option <= known_tools for option in case.acceptable_tools
        ):
            raise ValueError(f"Unknown tool label: {case.name}")
        if case.expected_action == "answer" and case.acceptable_tools != (frozenset(),):
            raise ValueError(f"Direct answer has a tool: {case.name}")
        if case.expected_action == "use_tools" and any(
            not option for option in case.acceptable_tools
        ):
            raise ValueError(f"Tool route has an empty option: {case.name}")
        if case.expected_action not in {"answer", "use_tools"}:
            raise ValueError(f"Invalid action label: {case.name}")
    if dict(counts) != expected or dict(holdout) != {category: 3 for category in expected}:
        raise ValueError("Router category or holdout coverage changed")
    labels = [
        {
            **asdict(case),
            "acceptable_tools": [sorted(option) for option in case.acceptable_tools],
        }
        for case in CASES
    ]
    content = json.dumps(labels, ensure_ascii=False, sort_keys=True)
    return {
        "case_count": len(CASES),
        "categories": dict(counts),
        "holdout_count": sum(holdout.values()),
        "dataset_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def evaluation_cases(split: str = "dev") -> list[ToolRouteCase]:
    validate_fixture()
    if split not in {"all", "dev", "holdout"}:
        raise ValueError("split must be all, dev, or holdout")
    return [case for case in CASES if split == "all" or case.split == split]
