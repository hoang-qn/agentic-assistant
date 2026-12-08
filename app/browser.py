"""Isolated Playwright sessions with explicit domain policy and approved clicks."""

from __future__ import annotations

import asyncio
import json
import os
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import urlsplit

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.actions import ActionStore
from app.config import database_location, get_settings

_thread: ContextVar[str | None] = ContextVar("browser_thread", default=None)


def set_browser_thread(value: str):
    return _thread.set(value)


def reset_browser_thread(token):
    _thread.reset(token)


def _allowed(url: str, domains: frozenset[str]) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    secure = parsed.scheme == "https" or (
        parsed.scheme == "http" and host in {"localhost", "127.0.0.1", "::1"}
    )
    return (secure and not parsed.username
            and not parsed.password and bool(domains)
            and any(host == domain or host.endswith("." + domain) for domain in domains))


class BrowserSessions:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._playwright = None
        self._browser = None
        self._sessions: dict[str, tuple] = {}

    async def _engine(self):
        if self._browser is None:
            project_browsers = Path(__file__).resolve().parents[1] / ".playwright-browsers"
            if project_browsers.is_dir():
                os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(project_browsers))
            try:
                from playwright.async_api import async_playwright
            except ImportError as error:
                raise RuntimeError("Install browser extras to enable Playwright.") from error
            self._playwright = await async_playwright().start()
            try:
                self._browser = await self._playwright.chromium.launch(headless=True)
            except Exception:
                await self._playwright.stop()
                self._playwright = None
                raise
        return self._browser

    async def session(self, thread_id: str, domains: frozenset[str]):
        async with self._lock:
            if thread_id in self._sessions:
                return self._sessions[thread_id][1]
            browser = await self._engine()
            if len(self._sessions) >= 5:
                oldest = next(iter(self._sessions))
                context, _ = self._sessions.pop(oldest)
                await context.close()
            context = await browser.new_context(accept_downloads=False)

            async def route_handler(route):
                if _allowed(route.request.url, domains):
                    await route.continue_()
                else:
                    await route.abort()

            await context.route("**/*", route_handler)
            page = await context.new_page()
            self._sessions[thread_id] = (context, page)
            return page

    async def close_all(self):
        async with self._lock:
            for context, _ in self._sessions.values():
                await context.close()
            self._sessions.clear()
            if self._browser:
                await self._browser.close()
                self._browser = None
            if self._playwright:
                await self._playwright.stop()
                self._playwright = None

    async def close(self, thread_id: str):
        async with self._lock:
            session = self._sessions.pop(thread_id, None)
            if session:
                await session[0].close()

    async def open(self, thread_id: str, url: str, domains: frozenset[str]) -> dict:
        if not _allowed(url, domains):
            raise PermissionError("Browser domain is not allowlisted.")
        page = await self.session(thread_id, domains)
        await page.goto(url, wait_until="domcontentloaded", timeout=15000)
        return await self.observe(thread_id)

    async def observe(self, thread_id: str) -> dict:
        if thread_id not in self._sessions:
            raise ValueError("No browser session for this conversation.")
        page = self._sessions[thread_id][1]
        text = (await page.locator("body").inner_text(timeout=5000))[:6000]
        elements = await page.locator("a,button,input,textarea,select").evaluate_all(
            "els => els.slice(0,30).map(e => ({tag:e.tagName.toLowerCase(),"
            "text:(e.innerText||e.getAttribute('aria-label')||'').slice(0,80),"
            "name:e.getAttribute('name'),id:e.id,type:e.getAttribute('type')}))"
        )
        return {"url": page.url, "title": await page.title(), "text": text,
                "elements": elements}

    async def fill(self, thread_id: str, selector: str, value: str) -> dict:
        if thread_id not in self._sessions:
            raise ValueError("No browser session for this conversation.")
        page = self._sessions[thread_id][1]
        await page.locator(selector).first.fill(value, timeout=5000)
        return await self.observe(thread_id)

    async def preview_click(self, thread_id: str, selector: str) -> dict:
        if thread_id not in self._sessions:
            raise ValueError("No browser session for this conversation.")
        page = self._sessions[thread_id][1]
        target = page.locator(selector).first
        if await target.count() == 0:
            raise ValueError("Element not found.")
        if await page.locator("input[type=password]").count():
            raise PermissionError("Forms with password fields require manual browser use.")
        label = (await target.inner_text(timeout=5000))[:120]
        fields = await page.locator("input,textarea,select").evaluate_all(
            "els => els.slice(0,30).filter(e => !['password','hidden'].includes(e.type)).map(e => "
            "({name:e.name||e.id,value:String(e.value).slice(0,200)}))"
        )
        return {"thread_id": thread_id, "url": page.url, "selector": selector,
                "element": label, "form_fields": fields}

    async def approved_click(self, payload: dict) -> dict:
        thread_id = payload["thread_id"]
        if thread_id not in self._sessions:
            raise ValueError("Browser session has ended.")
        page = self._sessions[thread_id][1]
        current = await self.preview_click(thread_id, payload["selector"])
        if (current["url"] != payload["url"]
                or current["element"] != payload["element"]
                or current["form_fields"] != payload["form_fields"]):
            raise ValueError("Page or form changed since approval preview.")
        await page.locator(payload["selector"]).first.click(timeout=5000)
        return await self.observe(thread_id)


browser_sessions = BrowserSessions()


def _domains() -> frozenset[str]:
    return frozenset(value.strip().lower() for value in
                     get_settings().browser_allowed_domains.split(",") if value.strip())


def _current_thread() -> str:
    thread_id = _thread.get()
    if not thread_id:
        raise RuntimeError("Browser tools require a conversation context.")
    return thread_id


def _safe_error(error: Exception) -> str:
    return json.dumps({"ok": False, "error": str(error)[:200]})


class OpenArgs(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


@tool(args_schema=OpenArgs)
async def browser_open(url: str) -> str:
    """Open a page in this conversation's isolated browser, restricted to approved domains."""

    try:
        result = await browser_sessions.open(_current_thread(), url, _domains())
        return json.dumps({"ok": True, **result}, ensure_ascii=False)
    except Exception as error:
        return _safe_error(error)


@tool
async def browser_observe() -> str:
    """Read page text and interactive elements from the current browser session."""

    try:
        result = await browser_sessions.observe(_current_thread())
        return json.dumps({"ok": True, **result}, ensure_ascii=False)
    except Exception as error:
        return _safe_error(error)


class FillArgs(BaseModel):
    selector: str = Field(min_length=1, max_length=200)
    value: str = Field(max_length=2000)


@tool(args_schema=FillArgs)
async def browser_fill(selector: str, value: str) -> str:
    """Fill a form field in the current isolated page; this never submits it."""

    try:
        result = await browser_sessions.fill(_current_thread(), selector, value)
        return json.dumps({"ok": True, **result}, ensure_ascii=False)
    except Exception as error:
        return _safe_error(error)


class ClickArgs(BaseModel):
    selector: str = Field(min_length=1, max_length=200)


@tool(args_schema=ClickArgs)
async def browser_propose_click(selector: str) -> str:
    """Preview a browser click or form submission and request user approval."""

    try:
        preview = await browser_sessions.preview_click(_current_thread(), selector)
        proposal = ActionStore(database_location(get_settings())).propose("browser_click", preview)
        return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)
    except Exception as error:
        return _safe_error(error)
