"""Bounded, evidence-first research workflow shared by the research skill."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from app.config import Settings, reset_settings_context, set_settings_context


@dataclass(frozen=True)
class ResearchReport:
    question: str
    queries: tuple[str, ...]
    sources: tuple[dict, ...]
    fields: tuple[str, ...]
    gaps: tuple[str, ...]

    def evidence_prompt(self, max_text_chars: int = 1800) -> str:
        evidence = [
            {
                "id": index,
                "title": source["title"],
                "url": source["url"],
                "published_date": source.get("published_date"),
                "source_type": source.get("source_type"),
                "year_verified_on_page": source.get("year_verified_on_page", False),
                "extracted_fields": {
                    key: value[:min(180, max_text_chars // 2)]
                    for key, value in source.get("extracted_fields", {}).items()
                },
                "evidence": str(source.get("text") or source.get("snippet", ""))[
                    :max_text_chars
                ],
            }
            for index, source in enumerate(self.sources, 1)
        ]
        return json.dumps(
            {"question": self.question, "queries": self.queries,
             "requested_fields": self.fields, "sources": evidence,
             "unverified": self.gaps},
            ensure_ascii=False,
        )


def plan_queries(question: str) -> tuple[str, ...]:
    """Generate distinct focused searches without silently changing the user's criteria."""

    clean = " ".join(question.split())[:400]
    years = list(dict.fromkeys(re.findall(r"\b20\d{2}\b", clean)))
    period = " ".join(years)
    if re.search(r"paper|nghiên cứu|research|study|literature", clean, re.I):
        match = re.search(r"\b(?:về|about)\s+(.+?)(?=\s+(?:năm|20\d{2})\b|[,.;])", clean, re.I)
        subject = match.group(1).strip() if match else clean
        subject = re.sub(r"^(?:tìm|find)\s+", "", subject, flags=re.I)[:120]
        metrics = "PSNR SSIM" if re.search(r"PSNR|SSIM", clean, re.I) else "benchmark"
        queries = [
            f"{subject} {period} research paper code",
            f"{subject} {years[0] if years else ''} arxiv {metrics}",
            f"{subject} {years[-1] if years else ''} arxiv CVPR paper",
        ]
    else:
        queries = [clean, f"{clean} nguồn chính thức", f"{clean} dữ liệu cập nhật"]
    return tuple(dict.fromkeys(query.strip()[:400] for query in queries if query.strip()))[:3]


def source_quality(source: dict) -> tuple[int, float]:
    host = urlsplit(source.get("url", "")).hostname or ""
    primary = (2 if host.endswith(("arxiv.org", "openreview.net", "ieee.org", ".edu"))
               or host in {"doi.org", "openaccess.thecvf.com"}
               else 1 if host.endswith(".gov") or host == "github.com" else 0)
    return primary, float(source.get("score") or 0)


def publication_date(value: object) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        try:
            return parsedate_to_datetime(value).date()
        except (TypeError, ValueError, IndexError):
            return None


def source_type(source: dict) -> str:
    parsed = urlsplit(source.get("url", ""))
    host, path = (parsed.hostname or ""), parsed.path.lower()
    if (
        (host.endswith("arxiv.org") and path.startswith(("/abs/", "/html/", "/pdf/")))
        or (host == "openaccess.thecvf.com" and "_paper.html" in path)
        or (host == "pmc.ncbi.nlm.nih.gov" and path.startswith("/articles/"))
        or (host.endswith("nature.com") and path.startswith("/articles/"))
        or (host.endswith("openreview.net") and path.startswith(("/forum", "/pdf")))
        or (host == "doi.org" and path != "/")
        or (host.endswith("ieee.org") and "/document/" in path)
        or (host.endswith("springer.com") and "/article/" in path)
        or (host.endswith("sciencedirect.com") and "/science/article/" in path)
    ):
        return "paper"
    if host == "github.com" and path.count("/") >= 2 and not path.startswith("/topics/"):
        return "code"
    return "other"


def _specific_title(source: dict, fetched: dict) -> str:
    candidate = str((fetched.get("source") or {}).get("title") or source["title"])
    if "open access repository" not in candidate.casefold():
        return candidate[:300]
    filename = urlsplit(source["url"]).path.rsplit("/", 1)[-1]
    stem = re.sub(r"_(?:CVPRW?|ICCVW?|WACV)_20\d{2}_paper\.html$", "", filename, flags=re.I)
    title = stem.replace("_", " ").replace(".html", "").strip()
    return title[:300] if len(title) > 20 else candidate[:300]


FIELD_PATTERNS = {
    "architecture": r"architecture|network|backbone|framework|kiến trúc|mô hình",
    "datasets": r"datasets?|benchmarks?|tập dữ liệu",
    "PSNR": r"\bPSNR\b",
    "SSIM": r"\bSSIM\b",
    "code": r"github|\bcode\b|mã nguồn",
}


def requested_fields(question: str) -> tuple[str, ...]:
    return tuple(field for field, pattern in FIELD_PATTERNS.items()
                 if re.search(pattern, question, re.I))


def extract_fields(text: str, fields: tuple[str, ...]) -> dict[str, str]:
    """Attach short verbatim evidence windows; absence is never treated as proof."""

    extracted = {}
    for field in fields:
        match = re.search(FIELD_PATTERNS[field], text, re.I)
        if match:
            start = max(0, match.start() - 65)
            end = min(len(text), match.end() + 100)
            extracted[field] = " ".join(text[start:end].split())[:180]
    return extracted


async def conduct_research(question: str, settings: Settings) -> ResearchReport:
    """Search three angles, deduplicate, verify dates, then read selected pages."""

    from app.fetch import web_fetch
    from app.search import web_search

    queries = plan_queries(question)
    fields = requested_fields(question)

    async def search(query: str) -> dict:
        token = set_settings_context(settings)
        try:
            raw = await asyncio.wait_for(
                web_search.ainvoke({"query": query, "max_results": 5}),
                timeout=settings.tool_timeout_seconds,
            )
            return json.loads(raw)
        except Exception:
            return {"ok": False, "sources": []}
        finally:
            reset_settings_context(token)

    results = await asyncio.gather(*(search(query) for query in queries))
    by_url: dict[str, dict] = {}
    for result in results:
        if result.get("ok") is not True:
            continue
        for source in result.get("sources", []):
            if not isinstance(source, dict) or not source.get("url"):
                continue
            url = source["url"]
            if url not in by_url or source_quality(source) > source_quality(by_url[url]):
                by_url[url] = source
    years = set(re.findall(r"\b20\d{2}\b", question))
    paper_request = bool(re.search(r"paper|bài báo|nghiên cứu|research", question, re.I))
    candidates = []
    for source in by_url.values():
        source["source_type"] = source_type(source)
        published = publication_date(source.get("published_date"))
        if published:
            source["published_date"] = published.isoformat()
        if years and published and str(published.year) not in years:
            continue
        if paper_request and source["source_type"] != "paper":
            continue
        candidates.append(source)
    selected = sorted(
        candidates,
        key=lambda source: (int(publication_date(source.get("published_date")) is not None),
                            *source_quality(source)),
        reverse=True,
    )[:5]

    async def read(source: dict) -> dict:
        token = set_settings_context(settings)
        try:
            raw = await asyncio.wait_for(
                web_fetch.ainvoke({"url": source["url"], "max_chars": 3500}),
                timeout=settings.tool_timeout_seconds,
            )
            fetched = json.loads(raw)
            if fetched.get("ok") is True:
                text = str(fetched.get("content") or "")[:3500]
                published = publication_date(source.get("published_date"))
                year_verified = bool(published and str(published.year) in (
                    text + " " + source["url"]
                ))
                source = {**source, "title": _specific_title(source, fetched),
                          "text": text, "year_verified_on_page": year_verified,
                          "extracted_fields": extract_fields(text, fields)}
        except Exception:
            pass
        finally:
            reset_settings_context(token)
        return source

    selected = list(await asyncio.gather(*(read(source) for source in selected)))
    gaps: list[str] = []
    if not selected:
        gaps.append("Không tìm được nguồn để kiểm chứng.")
    if years and not any(
        (published := publication_date(source.get("published_date")))
        and str(published.year) in years for source in selected
    ):
        gaps.append("Chưa xác minh được ngày công bố thuộc giai đoạn yêu cầu.")
    if any(not source.get("published_date") for source in selected):
        gaps.append("Một số nguồn không có ngày công bố xác minh được.")
    if years and any(not source.get("year_verified_on_page") for source in selected):
        gaps.append("Năm công bố của một số nguồn mới có trong metadata tìm kiếm, "
                    "chưa đối chiếu được trên trang gốc.")
    requested_count = re.search(r"\b(?:tìm|find)\s+(\d{1,2})\s+paper", question, re.I)
    if paper_request and requested_count and len(selected) < int(requested_count.group(1)):
        gaps.append(
            f"Chỉ xác minh được {len(selected)} nguồn bài báo trong {requested_count.group(1)} "
            "bài được yêu cầu; không tự thêm bài chưa kiểm chứng."
        )
    if date.today().year < min(map(int, years), default=0):
        gaps.append("Giai đoạn được hỏi nằm trong tương lai.")
    return ResearchReport(question, queries, tuple(selected), fields, tuple(gaps))
