"""Bounded research and knowledge subagents with isolated evidence contracts."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

from app.config import Settings, reset_settings_context, set_settings_context
from app.research import conduct_research


@dataclass(frozen=True)
class AgentResult:
    role: str
    status: str
    sources: tuple[dict, ...]
    evidence: tuple[dict, ...]
    error: str = ""


@dataclass(frozen=True)
class DelegatedTask:
    role: str
    query: str
    max_sources: int


def plan_delegation(message: str) -> tuple[DelegatedTask, DelegatedTask]:
    clean = re.sub(r"^/collaborate\s+", "", message, flags=re.I).strip()
    subject = re.split(
        r"\b(?:và so sánh|so sánh với|compare with|đối chiếu với)\b",
        clean, maxsplit=1, flags=re.I,
    )[0].strip()
    subject = re.sub(r"^(?:tìm|find)\s+", "", subject, flags=re.I).strip() or clean
    return (DelegatedTask("research", subject, 3),
            DelegatedTask("knowledge", subject, 2))


def needs_collaboration(message: str) -> bool:
    text = message.casefold()
    if text.startswith("/collaborate "):
        return True
    has_internal = any(value in text for value in
                       ("tài liệu", "document", "upload", "knowledge base", "file của tôi"))
    has_external = any(value in text for value in
                       ("mới nhất", "gần đây", "trên web", "internet", "research", "nghiên cứu"))
    return has_internal and has_external


async def research_agent(question: str, settings: Settings) -> AgentResult:
    """External evidence only; never receives chat history or uploaded document text."""

    try:
        report = await asyncio.wait_for(
            conduct_research(question, settings),
            timeout=settings.tool_timeout_seconds * 2,
        )
        return AgentResult("research", "complete" if report.sources else "empty",
                           report.sources, tuple({"gap": gap} for gap in report.gaps))
    except Exception:
        return AgentResult("research", "error", (), (), "Web research failed.")


async def knowledge_agent(question: str, settings: Settings) -> AgentResult:
    """Internal document evidence only; no web tool or prior chat state."""

    from app.knowledge import search_knowledge_base

    token = set_settings_context(settings)
    try:
        raw = await asyncio.wait_for(search_knowledge_base.ainvoke(
            {"query": question[:1200], "top_k": 3}
        ), timeout=settings.tool_timeout_seconds)
        payload = json.loads(raw)
        if not payload.get("ok"):
            return AgentResult("knowledge", "error", (), (), "Knowledge search failed.")
        sources = tuple(payload.get("sources", [])[:3])
        evidence = tuple({"text": item.get("text", "")[:2500],
                          "source_url": item.get("source_url"),
                          "page": item.get("page")} for item in payload.get("results", [])[:3])
        return AgentResult("knowledge", "complete" if sources else "empty", sources, evidence)
    except Exception:
        return AgentResult("knowledge", "error", (), (), "Knowledge search failed.")
    finally:
        reset_settings_context(token)


async def run_collaboration(question: str, settings: Settings) -> tuple[AgentResult, AgentResult]:
    """Delegate independent read tasks in parallel; keep separate source contracts."""

    research_task, knowledge_task = plan_delegation(question)
    research, knowledge = await asyncio.gather(
        research_agent(research_task.query, settings),
        knowledge_agent(knowledge_task.query, settings),
    )
    return research, knowledge


def aggregate_evidence(
    results: tuple[AgentResult, AgentResult], max_text_chars: int = 1500
) -> tuple[str, list[dict]]:
    sources: list[dict] = []
    roles: list[dict] = []
    for result in results:
        numbered = []
        allocation = 3 if result.role == "research" else 2
        for source in result.sources[:allocation]:
            if len(sources) >= 5:
                break
            number = len(sources) + 1
            item = {"citation_number": number, **source}
            sources.append(item)
            numbered.append(item)
        compact_evidence = [
            {key: value[:max_text_chars] if key == "text" and isinstance(value, str)
             else value for key, value in item.items()}
            for item in result.evidence
        ]
        compact_sources = [
            {key: value[:max_text_chars] if key in {"text", "snippet"}
             and isinstance(value, str) else
             {field: excerpt[:max_text_chars // 3] for field, excerpt in value.items()}
             if key == "extracted_fields" and isinstance(value, dict) else value
             for key, value in source.items()}
            for source in numbered
        ]
        roles.append({"role": result.role, "status": result.status,
                      "sources": compact_sources, "evidence": compact_evidence,
                      "error": result.error})
    prompt = json.dumps({"subagents": roles}, ensure_ascii=False, default=list)
    return prompt, sources
