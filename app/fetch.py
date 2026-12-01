"""SSRF-resistant page fetching and bounded HTML-to-text extraction."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpcore
import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_FETCH_URL_LENGTH = 2_048
MAX_DOWNLOAD_BYTES = 1_000_000
MAX_FETCH_CHARACTERS = 12_000
MAX_REDIRECTS = 5
DEFAULT_FETCH_CHARACTERS = 6_000
FETCH_USER_AGENT = "AgenticAssistant/0.1 (+web research)"
_IPV6_TRANSLATION_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("2001:20::/28"),
)
_BLOCKED_TAGS = {
    "aside",
    "button",
    "footer",
    "form",
    "header",
    "iframe",
    "nav",
    "noscript",
    "script",
    "style",
    "svg",
    "template",
}
_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_BLOCK_TAGS = {
    "article",
    "blockquote",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "main",
    "ol",
    "p",
    "section",
    "table",
    "tr",
    "ul",
}
_NOISE_CLASS = re.compile(
    r"(?:^|[-_\s])(ad|ads|advert|advertisement|breadcrumb|cookie|consent|"
    r"menu|navbar|navigation|paywall|promo|related|share|sidebar|social)(?:$|[-_\s])",
    re.IGNORECASE,
)
_DOMAIN_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)


class WebFetchError(RuntimeError):
    """A fetch failure with a stable code and a safe user-facing message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class WebFetchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=MAX_FETCH_URL_LENGTH)
    max_chars: int = Field(
        default=DEFAULT_FETCH_CHARACTERS,
        ge=100,
        le=MAX_FETCH_CHARACTERS,
        description="Maximum extracted page characters returned to the assistant",
    )

    @field_validator("url")
    @classmethod
    def url_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("URL cannot be blank.")
        return value.strip()


@dataclass(frozen=True)
class ValidatedURL:
    """Canonical request URL and the exact destination used for its connection."""

    request_url: str
    hostname: str
    port: int


def _normalize_hostname(hostname: str) -> str:
    if "%" in hostname:
        raise WebFetchError(
            "fetch_destination_blocked", "The requested destination is not allowed."
        )
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            normalized = hostname.rstrip(".").encode("idna").decode("ascii").lower()
        except UnicodeError as error:
            raise WebFetchError("fetch_invalid_url", "The URL hostname is invalid.") from error
        if normalized == "localhost" or normalized.endswith((".localhost", ".local", ".internal")):
            raise WebFetchError(
                "fetch_destination_blocked", "The requested destination is not allowed."
            ) from None
        labels = normalized.split(".")
        if (
            len(labels) < 2
            or len(normalized) > 253
            or any(not _DOMAIN_LABEL.fullmatch(label) for label in labels)
        ):
            raise WebFetchError("fetch_invalid_url", "The URL hostname is invalid.") from None
        return normalized
    if not address.is_global:
        raise WebFetchError(
            "fetch_destination_blocked", "The requested destination is not allowed."
        )
    return address.compressed.lower()


def validate_fetch_url(value: str) -> ValidatedURL:
    """Allow only public HTTP(S) URLs on standard ports, without embedded credentials."""

    if not isinstance(value, str) or not value.strip() or len(value) > MAX_FETCH_URL_LENGTH:
        raise WebFetchError("fetch_invalid_url", "Provide a valid public HTTP or HTTPS URL.")
    try:
        parts = urlsplit(value.strip())
        hostname_value = parts.hostname
        port = parts.port
    except ValueError as error:
        raise WebFetchError("fetch_invalid_url", "The URL is malformed.") from error
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not hostname_value:
        raise WebFetchError("fetch_invalid_url", "Only public HTTP and HTTPS URLs can be fetched.")
    if parts.username is not None or parts.password is not None:
        raise WebFetchError(
            "fetch_invalid_url", "URLs with embedded credentials cannot be fetched."
        )
    default_port = 443 if scheme == "https" else 80
    port = default_port if port is None else port
    if port != default_port:
        raise WebFetchError("fetch_destination_blocked", "Only standard web ports can be fetched.")
    hostname = _normalize_hostname(hostname_value)
    netloc = f"[{hostname}]" if ":" in hostname else hostname
    request_url = urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))
    return ValidatedURL(request_url=request_url, hostname=hostname, port=port)


def _public_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        address = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError as error:
        raise WebFetchError(
            "fetch_dns_failed", "The page hostname did not resolve safely."
        ) from error
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if isinstance(address, ipaddress.IPv6Address) and any(
        address in network for network in _IPV6_TRANSLATION_NETWORKS
    ):
        raise WebFetchError(
            "fetch_destination_blocked", "The requested destination is not allowed."
        )
    if not address.is_global:
        raise WebFetchError(
            "fetch_destination_blocked", "The requested destination is not allowed."
        )
    return address


async def resolve_public_addresses(hostname: str, port: int) -> tuple[str, ...]:
    """Resolve once, reject any non-public answer, and return IPs to pin at connect time."""

    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            loop = asyncio.get_running_loop()
            records = await loop.getaddrinfo(
                hostname,
                port,
                family=socket.AF_UNSPEC,
                type=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
            )
        except (OSError, socket.gaierror) as error:
            raise WebFetchError(
                "fetch_dns_failed", "The page hostname could not be resolved."
            ) from error
        addresses = tuple(dict.fromkeys(record[4][0] for record in records))
        if not addresses:
            raise WebFetchError(
                "fetch_dns_failed", "The page hostname could not be resolved."
            ) from None
    else:
        addresses = (literal.compressed,)

    unique_addresses = tuple(dict.fromkeys(addresses))
    return tuple(str(_public_ip(address)) for address in unique_addresses)


class _PinnedNetworkStream:
    """Asyncio stream adapter for httpcore's network stream protocol."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            return await asyncio.wait_for(self.reader.read(max_bytes), timeout)
        except TimeoutError as error:
            raise httpcore.ReadTimeout("Page read timed out") from error

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        try:
            self.writer.write(buffer)
            await asyncio.wait_for(self.writer.drain(), timeout)
        except TimeoutError as error:
            raise httpcore.WriteTimeout("Page write timed out") from error

    async def start_tls(
        self,
        ssl_context,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> _PinnedNetworkStream:
        try:
            await asyncio.wait_for(
                self.writer.start_tls(
                    ssl_context,
                    server_hostname=server_hostname,
                    ssl_handshake_timeout=timeout,
                ),
                timeout,
            )
        except TimeoutError as error:
            raise httpcore.ConnectTimeout("TLS handshake timed out") from error
        return self

    async def aclose(self) -> None:
        self.writer.close()
        try:
            await asyncio.wait_for(self.writer.wait_closed(), 1)
        except (OSError, TimeoutError):
            pass

    def get_extra_info(self, info: str) -> Any:
        return self.writer.get_extra_info(info)


class _PinnedNetworkBackend:
    """Connect only to addresses resolved and approved for this request."""

    def __init__(self) -> None:
        self.destinations: dict[tuple[str, int], tuple[str, ...]] = {}

    def add_pin(self, hostname: str, port: int, addresses: tuple[str, ...]) -> None:
        self.destinations[(hostname, port)] = addresses

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ) -> _PinnedNetworkStream:
        del socket_options
        addresses = self.destinations.get((host.lower(), port))
        if not addresses:
            raise httpcore.ConnectError("Unvalidated destination")
        last_error: Exception | None = None
        for address in addresses:
            try:
                local_addr = (local_address, 0) if local_address else None
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(address, port, local_addr=local_addr), timeout
                )
                return _PinnedNetworkStream(reader, writer)
            except TimeoutError:
                last_error = httpcore.ConnectTimeout("Page connection timed out")
            except OSError as error:
                last_error = httpcore.ConnectError(str(error))
        if last_error is not None:
            raise last_error
        raise httpcore.ConnectError("No validated destination addresses")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options=None,
    ) -> _PinnedNetworkStream:
        del path, timeout, socket_options
        raise httpcore.ConnectError("Unix sockets are not permitted")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class _CoreResponseStream(httpx.AsyncByteStream):
    def __init__(self, stream) -> None:
        self.stream = stream

    async def __aiter__(self):
        async for chunk in self.stream:
            yield chunk

    async def aclose(self) -> None:
        await self.stream.aclose()


class _PinnedHTTPTransport(httpx.AsyncBaseTransport):
    """HTTPX transport that maps each validated hostname to its pinned public IPs."""

    def __init__(self, validated: ValidatedURL, addresses: tuple[str, ...]) -> None:
        self.pins = {validated.hostname: addresses}
        self.ports = {validated.hostname: validated.port}
        self.backend = _PinnedNetworkBackend()
        self.backend.add_pin(validated.hostname, validated.port, addresses)
        self.pool = httpcore.AsyncConnectionPool(
            max_connections=1,
            max_keepalive_connections=0,
            network_backend=self.backend,
        )

    def add_pin(self, validated: ValidatedURL, addresses: tuple[str, ...]) -> None:
        self.pins[validated.hostname] = addresses
        self.ports[validated.hostname] = validated.port
        self.backend.add_pin(validated.hostname, validated.port, addresses)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        hostname = request.url.host.lower()
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        if hostname not in self.pins or port != self.ports.get(hostname):
            raise httpx.ConnectError("Unvalidated destination", request=request)
        core_request = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        try:
            response = await self.pool.handle_async_request(core_request)
        except httpcore.TimeoutException as error:
            raise httpx.TimeoutException(str(error), request=request) from error
        except httpcore.NetworkError as error:
            raise httpx.NetworkError(str(error), request=request) from error
        except httpcore.ProtocolError as error:
            raise httpx.ProtocolError(str(error), request=request) from error
        return httpx.Response(
            status_code=response.status,
            headers=response.headers,
            stream=_CoreResponseStream(response.stream),
            extensions=response.extensions,
            request=request,
        )

    async def aclose(self) -> None:
        await self.pool.aclose()


def _parse_html(content: str) -> tuple[str, str]:
    parser = _ReadableHTMLParser()
    parser.feed(content)
    parser.close()
    readable = "\n".join(
        " ".join(line.split()) for line in "".join(parser.parts).splitlines() if line.strip()
    )
    title = " ".join(" ".join(parser.title_parts).split())[:300]
    return readable, title


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []

    def _inside_title(self) -> bool:
        return any(tag == "title" and not skipped for tag, skipped in self.stack)

    @staticmethod
    def _is_noise(attrs: dict[str, str | None]) -> bool:
        return any(
            _NOISE_CLASS.search(value or "")
            for key in ("class", "id")
            for value in [attrs.get(key)]
        )

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        inherited_skip = bool(self.stack and self.stack[-1][1])
        skipped = inherited_skip or tag in _BLOCKED_TAGS or self._is_noise(attrs)
        if not skipped and tag != "title":
            if tag in _BLOCK_TAGS:
                self.parts.append("\n")
            if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                self.parts.append("#" * int(tag[1]) + " ")
            elif tag == "li":
                self.parts.append("- ")
            elif tag == "br":
                self.parts.append("\n")
        if tag not in _VOID_TAGS:
            self.stack.append((tag, skipped))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        matching_index = next(
            (index for index in range(len(self.stack) - 1, -1, -1) if self.stack[index][0] == tag),
            None,
        )
        if matching_index is None:
            return
        closed = self.stack[matching_index:]
        del self.stack[matching_index:]
        if any(skipped for _closed_tag, skipped in closed):
            return
        if tag == "title":
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        else:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self.stack and self.stack[-1][1]:
            return
        if self._inside_title():
            self.title_parts.append(data)
        else:
            trimmed = data.lstrip()
            if trimmed and trimmed[0] in ",.;:!?%)]}":
                while self.parts and self.parts[-1].isspace():
                    self.parts.pop()
                if self.parts:
                    self.parts[-1] = self.parts[-1].rstrip()
                data = trimmed
            self.parts.append(data)


async def _read_response_body(response: httpx.Response) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    truncated = False
    async for chunk in response.aiter_bytes():
        remaining = MAX_DOWNLOAD_BYTES - total
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            truncated = True
            break
        chunks.append(chunk)
        total += len(chunk)
        if total >= MAX_DOWNLOAD_BYTES:
            truncated = True
            break
    return b"".join(chunks), truncated


def _http_status_error(status: int) -> WebFetchError:
    if status == 403:
        return WebFetchError("fetch_forbidden", "The website denied access to this page.")
    if status == 404:
        return WebFetchError("fetch_not_found", "The requested page was not found.")
    if status == 429:
        return WebFetchError("fetch_rate_limited", "The website is rate-limiting page requests.")
    if status >= 500:
        return WebFetchError("fetch_upstream_error", "The website is temporarily unavailable.")
    return WebFetchError("fetch_http_error", f"The website returned HTTP {status}.")


async def fetch_page(
    url: str,
    *,
    max_chars: int = DEFAULT_FETCH_CHARACTERS,
    timeout_seconds: float = 15,
    transport: httpx.AsyncBaseTransport | None = None,
    resolver=resolve_public_addresses,
) -> dict[str, Any]:
    """Fetch a bounded public page, validating and pinning every redirect destination."""

    arguments = WebFetchArguments(url=url, max_chars=max_chars)
    current = validate_fetch_url(arguments.url)
    addresses = await resolver(current.hostname, current.port)
    active_transport = transport or _PinnedHTTPTransport(current, addresses)
    if isinstance(active_transport, _PinnedHTTPTransport):
        active_transport.add_pin(current, addresses)
    async with httpx.AsyncClient(
        transport=active_transport,
        timeout=timeout_seconds,
        follow_redirects=False,
        trust_env=False,
        headers={
            "User-Agent": FETCH_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain",
        },
    ) as client:
        for redirect_index in range(MAX_REDIRECTS + 1):
            try:
                async with client.stream("GET", current.request_url) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise WebFetchError(
                                "fetch_redirect_invalid",
                                "The website returned an invalid redirect.",
                            )
                        if redirect_index >= MAX_REDIRECTS:
                            raise WebFetchError(
                                "fetch_redirect_limit", "The page exceeded the redirect limit."
                            )
                        redirect_url = urljoin(current.request_url, location)
                        next_url = validate_fetch_url(redirect_url)
                        if (
                            urlsplit(current.request_url).scheme == "https"
                            and urlsplit(next_url.request_url).scheme == "http"
                        ):
                            raise WebFetchError(
                                "fetch_redirect_blocked", "Secure pages cannot redirect to HTTP."
                            )
                        next_addresses = await resolver(next_url.hostname, next_url.port)
                        if isinstance(active_transport, _PinnedHTTPTransport):
                            active_transport.add_pin(next_url, next_addresses)
                        current = next_url
                        continue
                    if response.status_code < 200 or response.status_code >= 300:
                        raise _http_status_error(response.status_code)

                    content_type = response.headers.get("content-type", "").split(";", 1)[0]
                    content_type = content_type.strip().lower()
                    if content_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                        raise WebFetchError(
                            "fetch_unsupported_content_type",
                            "This page is not HTML or plain text and cannot be read.",
                        )
                    raw_body, download_truncated = await _read_response_body(response)
                    try:
                        raw_text = raw_body.decode(response.encoding or "utf-8", errors="replace")
                    except (LookupError, UnicodeError):
                        raw_text = raw_body.decode("utf-8", errors="replace")
                    if content_type == "text/plain":
                        extracted = "\n".join(
                            " ".join(line.split()) for line in raw_text.splitlines() if line.strip()
                        )
                        title = ""
                    else:
                        extracted, title = _parse_html(raw_text)
                    if not extracted.strip():
                        raise WebFetchError(
                            "fetch_empty_content", "No readable text was found on this page."
                        )
                    truncated = download_truncated or len(extracted) > arguments.max_chars
                    extracted = extracted[: arguments.max_chars].strip()
                    final_url = current.request_url
                    source = {
                        "url": arguments.url,
                        "final_url": final_url,
                        "title": title or current.hostname,
                        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "last_modified": response.headers.get("last-modified"),
                        "content_type": content_type,
                        "snippet": extracted[:600],
                        "content_chars": len(extracted),
                        "truncated": truncated,
                    }
                    return {"ok": True, "source": source, "content": extracted}
            except httpx.TimeoutException as error:
                raise WebFetchError(
                    "fetch_timeout", "The page request timed out. Try again shortly."
                ) from error
            except httpx.HTTPError as error:
                raise WebFetchError(
                    "fetch_connection_failed", "Could not connect to the requested page."
                ) from error
    raise WebFetchError("fetch_redirect_limit", "The page exceeded the redirect limit.")


def _error_payload(error: WebFetchError) -> str:
    return json.dumps(
        {"ok": False, "error": {"code": error.code, "message": str(error)}},
        ensure_ascii=False,
        separators=(",", ":"),
    )


@tool(args_schema=WebFetchArguments)
async def web_fetch(url: str, max_chars: int = DEFAULT_FETCH_CHARACTERS) -> str:
    """Read a specific public web page after its URL is known.

    Use this to inspect a page found by web search or supplied by the user; it
    does not discover pages. Returns bounded page text and citation metadata.
    Do not use it for files uploaded to the assistant.
    """

    from app.config import get_settings

    try:
        result = await fetch_page(
            url,
            max_chars=max_chars,
            timeout_seconds=get_settings().tool_timeout_seconds,
        )
    except WebFetchError as error:
        return _error_payload(error)
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
