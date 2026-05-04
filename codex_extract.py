#!/usr/bin/env python3
"""Export readable logs from Codex CLI JSONL session files."""

from __future__ import annotations

import argparse
import html
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


DEFAULT_SESSIONS_DIR = Path.home() / ".codex" / "sessions"
DEFAULT_OUTPUT_DIR = Path.cwd() / "codex-logs"

BOILERPLATE_MARKERS = (
    "agents.md instructions",
    "<environment_context>",
    "<permissions instructions>",
    "<collaboration_mode>",
    "## skills",
)

EXPORT_ROLE_TITLES = {
    "user": "## User",
    "assistant": "## Codex",
    "developer": "### Developer Message",
    "reasoning": "### Reasoning Summary",
    "tool_use": "### Tool Use",
    "tool_result": "### Tool Result",
    "web_search": "### Web Search",
}


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    timestamp: str = ""


@dataclass(frozen=True)
class SearchResult:
    file_path: Path
    speaker: str
    matched_content: str
    timestamp: str


@dataclass(frozen=True)
class SessionMeta:
    session_id: str
    cwd: str = ""
    timestamp: str = ""


@dataclass(frozen=True)
class SessionSummary:
    path: Path
    meta: SessionMeta
    modified: datetime
    size_kb: float
    preview: str
    message_count: int


class LocalPathRedactor:
    """Redact the current user's home directory from exported content."""

    def __init__(self, enabled: bool = True, home: Optional[Path] = None) -> None:
        self.enabled = enabled
        self.home = (home or Path.home()).expanduser()
        self._patterns = self._build_patterns(self.home)

    @staticmethod
    def _build_patterns(home: Path) -> Tuple[str, ...]:
        raw_home = str(home)
        patterns = {raw_home, home.as_posix()}
        return tuple(sorted((p for p in patterns if p and p != "/"), key=len, reverse=True))

    def redact(self, value: str) -> str:
        if not self.enabled or not value:
            return value

        redacted = value
        for pattern in self._patterns:
            redacted = redacted.replace(pattern, "~")
        return redacted


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """Yield JSON objects from a JSONL file, skipping invalid lines."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    yield item
    except OSError as exc:
        print(f"Warning: could not read {path}: {exc}")


def extract_text_content(content: Any) -> str:
    """Extract plain text from Codex message content payloads."""
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    parts: List[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in {"input_text", "output_text", "text"}:
            continue
        text = item.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def format_jsonish(value: Any) -> str:
    """Pretty-print dictionaries, lists, and JSON-looking strings."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False)

    if value is None:
        return ""

    if not isinstance(value, str):
        return str(value)

    stripped = value.strip()
    if not stripped:
        return ""

    if stripped[0] in "[{" and stripped[-1] in "]}":
        try:
            return json.dumps(json.loads(stripped), indent=2, ensure_ascii=False)
        except (TypeError, ValueError):
            return value

    return value


def parse_iso_datetime(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def compact_text(value: str, limit: int = 100) -> str:
    text = re.sub(r"\s+", " ", value).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def is_boilerplate_user_message(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in BOILERPLATE_MARKERS)


def clean_preview_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if not text or is_boilerplate_user_message(text):
        return ""

    if len(text) > 400 and text.count(" ") < 5:
        return ""

    return compact_text(text)


def safe_filename_token(value: str, fallback: str = "session") -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-._")
    return token or fallback


class CodexConversationExtractor:
    """Find, parse, and export Codex CLI conversations."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        sessions_dir: Optional[Path] = None,
        redact_local_paths: bool = True,
    ) -> None:
        self.sessions_dir = (sessions_dir or DEFAULT_SESSIONS_DIR).expanduser()
        self.output_dir = (output_dir or DEFAULT_OUTPUT_DIR).expanduser()
        self.redactor = LocalPathRedactor(enabled=redact_local_paths)

    def find_sessions(self) -> List[Path]:
        """Find Codex JSONL session files sorted by most recent first."""
        if not self.sessions_dir.exists():
            return []

        sessions = [path for path in self.sessions_dir.rglob("*.jsonl") if path.is_file()]
        return sorted(
            sessions,
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

    def load_session_meta(self, jsonl_path: Path) -> SessionMeta:
        """Read the first session_meta record from a session file."""
        fallback_id = jsonl_path.stem
        meta = SessionMeta(session_id=fallback_id)

        for entry in iter_jsonl(jsonl_path):
            if entry.get("type") != "session_meta":
                continue

            payload = entry.get("payload")
            if not isinstance(payload, dict):
                break

            session_id = str(payload.get("id") or fallback_id)
            cwd = self.redactor.redact(str(payload.get("cwd") or ""))
            timestamp = str(payload.get("timestamp") or entry.get("timestamp") or "")
            meta = SessionMeta(session_id=session_id, cwd=cwd, timestamp=timestamp)
            break

        return meta

    def _message_from_payload(
        self,
        payload: Dict[str, Any],
        timestamp: str,
        detailed: bool,
    ) -> Optional[Message]:
        role = str(payload.get("role") or "")
        content = extract_text_content(payload.get("content"))
        content = self.redactor.redact(content)

        if not role or not content.strip():
            return None

        if role == "user" and not detailed and is_boilerplate_user_message(content):
            return None

        if role in {"user", "assistant"} or detailed:
            return Message(role=role, content=content, timestamp=timestamp)

        return None

    def _reasoning_from_payload(
        self,
        payload: Dict[str, Any],
        timestamp: str,
    ) -> Optional[Message]:
        summary = payload.get("summary")
        if isinstance(summary, list):
            parts: List[str] = []
            for item in summary:
                if isinstance(item, dict) and item.get("type") == "summary_text":
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
            if parts:
                return Message(
                    role="reasoning",
                    content=self.redactor.redact("\n\n".join(parts)),
                    timestamp=timestamp,
                )

        content = payload.get("content")
        if isinstance(content, str) and content.strip():
            return Message(
                role="reasoning",
                content=self.redactor.redact(content),
                timestamp=timestamp,
            )

        return None

    def _tool_message_from_payload(
        self,
        payload_type: str,
        payload: Dict[str, Any],
        timestamp: str,
    ) -> Optional[Message]:
        call_id = str(payload.get("call_id") or "")

        if payload_type == "function_call":
            name = str(payload.get("name") or "unknown")
            arguments = self.redactor.redact(format_jsonish(payload.get("arguments")))
            content = f"Tool: {name}\nCall ID: {call_id}\nArguments:\n{arguments}".strip()
            return Message(role="tool_use", content=content, timestamp=timestamp)

        if payload_type == "function_call_output":
            output = self.redactor.redact(format_jsonish(payload.get("output")))
            content = f"Call ID: {call_id}\n{output}".strip()
            return Message(role="tool_result", content=content, timestamp=timestamp)

        if payload_type == "custom_tool_call":
            name = str(payload.get("name") or "custom_tool")
            status = str(payload.get("status") or "")
            tool_input = self.redactor.redact(format_jsonish(payload.get("input")))
            content = (
                f"Custom Tool: {name}\n"
                f"Status: {status}\n"
                f"Call ID: {call_id}\n"
                f"Input:\n{tool_input}"
            ).strip()
            return Message(role="tool_use", content=content, timestamp=timestamp)

        if payload_type == "custom_tool_call_output":
            output = self.redactor.redact(format_jsonish(payload.get("output")))
            content = f"Custom Tool Result\nCall ID: {call_id}\n{output}".strip()
            return Message(role="tool_result", content=content, timestamp=timestamp)

        if payload_type == "web_search_call":
            status = str(payload.get("status") or "")
            action = payload.get("action")
            query = ""
            if isinstance(action, dict):
                query = str(action.get("query") or "")
            content = f"Web Search\nStatus: {status}\nQuery: {query}".strip()
            return Message(role="web_search", content=content, timestamp=timestamp)

        return None

    def extract_conversation(
        self,
        jsonl_path: Path,
        detailed: bool = False,
    ) -> Tuple[List[Message], SessionMeta]:
        """Extract conversation messages from a Codex JSONL session file."""
        messages: List[Message] = []
        session_meta = self.load_session_meta(jsonl_path)

        for entry in iter_jsonl(jsonl_path):
            if entry.get("type") != "response_item":
                continue

            payload = entry.get("payload")
            if not isinstance(payload, dict):
                continue

            payload_type = str(payload.get("type") or "")
            timestamp = str(entry.get("timestamp") or "")

            message: Optional[Message]
            if payload_type == "message":
                message = self._message_from_payload(payload, timestamp, detailed)
            elif not detailed:
                message = None
            elif payload_type == "reasoning":
                message = self._reasoning_from_payload(payload, timestamp)
            else:
                message = self._tool_message_from_payload(payload_type, payload, timestamp)

            if message is not None:
                messages.append(message)

        return messages, session_meta

    def _session_summary(self, session_path: Path) -> SessionSummary:
        meta = self.load_session_meta(session_path)
        first_user_message = ""
        message_count = 0

        for entry in iter_jsonl(session_path):
            if entry.get("type") != "response_item":
                continue

            payload = entry.get("payload")
            if not isinstance(payload, dict) or payload.get("type") != "message":
                continue

            role = str(payload.get("role") or "")
            if role not in {"user", "assistant"}:
                continue

            content = self.redactor.redact(extract_text_content(payload.get("content")))
            if not content.strip():
                continue
            if role == "user" and is_boilerplate_user_message(content):
                continue

            message_count += 1
            if role == "user" and not first_user_message:
                first_user_message = clean_preview_text(content)

        stat = session_path.stat()
        return SessionSummary(
            path=session_path,
            meta=meta,
            modified=datetime.fromtimestamp(stat.st_mtime),
            size_kb=stat.st_size / 1024,
            preview=first_user_message or "No preview available",
            message_count=message_count,
        )

    def list_recent_sessions(self, limit: Optional[int] = None) -> List[Path]:
        """Print recent sessions and return the displayed paths."""
        sessions = self.find_sessions()
        if not sessions:
            print(f"No Codex sessions found in {self.sessions_dir}")
            return []

        shown = sessions[:limit] if limit else sessions
        print(f"\nFound {len(sessions)} Codex sessions")
        print("=" * 80)

        for index, session_path in enumerate(shown, 1):
            summary = self._session_summary(session_path)
            cwd = summary.meta.cwd or "Unknown"
            session_id = summary.meta.session_id
            print(f"\n{index}. {cwd}")
            print(f"   Session: {session_id[:8]}...")
            print(f"   Modified: {summary.modified.strftime('%Y-%m-%d %H:%M')}")
            print(f"   Messages: {summary.message_count}")
            print(f"   Size: {summary.size_kb:.1f} KB")
            print(f"   Preview: {summary.preview}")

        print("\n" + "=" * 80)
        return shown

    def _date_parts_from_messages(
        self,
        messages: Sequence[Message],
        fallback_iso_ts: str = "",
    ) -> Tuple[str, str]:
        iso_ts = messages[0].timestamp if messages else fallback_iso_ts
        parsed = parse_iso_datetime(iso_ts) if iso_ts else None
        if parsed is not None:
            return parsed.strftime("%Y-%m-%d"), parsed.strftime("%H:%M:%S")

        now = datetime.now()
        return now.strftime("%Y-%m-%d"), ""

    def _output_path(self, session_id: str, date_str: str, suffix: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        token = safe_filename_token(session_id)[:8]
        return self.output_dir / f"codex-conversation-{date_str}-{token}.{suffix}"

    def save_as_markdown(
        self,
        messages: Sequence[Message],
        session_id: str,
        session_timestamp: str = "",
    ) -> Optional[Path]:
        if not messages:
            return None

        date_str, time_str = self._date_parts_from_messages(messages, session_timestamp)
        output_path = self._output_path(session_id, date_str, "md")

        with output_path.open("w", encoding="utf-8") as handle:
            handle.write("# Codex Conversation Log\n\n")
            handle.write(f"Session ID: {session_id}\n")
            handle.write(f"Date: {date_str}")
            if time_str:
                handle.write(f" {time_str}")
            handle.write("\n\n---\n\n")

            for message in messages:
                title = EXPORT_ROLE_TITLES.get(message.role, f"## {message.role}")
                handle.write(f"{title}\n\n")
                handle.write(f"{message.content}\n\n")
                handle.write("---\n\n")

        return output_path

    def save_as_json(
        self,
        messages: Sequence[Message],
        session_id: str,
        session_timestamp: str = "",
    ) -> Optional[Path]:
        if not messages:
            return None

        date_str, _ = self._date_parts_from_messages(messages, session_timestamp)
        output_path = self._output_path(session_id, date_str, "json")
        payload = {
            "session_id": session_id,
            "date": date_str,
            "message_count": len(messages),
            "messages": [asdict(message) for message in messages],
        }

        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")

        return output_path

    def save_as_html(
        self,
        messages: Sequence[Message],
        session_id: str,
        session_timestamp: str = "",
    ) -> Optional[Path]:
        if not messages:
            return None

        date_str, time_str = self._date_parts_from_messages(messages, session_timestamp)
        output_path = self._output_path(session_id, date_str, "html")

        with output_path.open("w", encoding="utf-8") as handle:
            handle.write("<!doctype html>\n")
            handle.write("<html lang=\"en\">\n<head>\n")
            handle.write("  <meta charset=\"utf-8\">\n")
            handle.write(
                "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            )
            handle.write(f"  <title>Codex Conversation - {html.escape(session_id[:8])}</title>\n")
            handle.write("  <style>\n")
            handle.write(
                "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', "
                "sans-serif; line-height: 1.6; color: #1f2937; max-width: 960px; "
                "margin: 0 auto; padding: 24px; background: #f8fafc; }\n"
            )
            handle.write(
                "    header, .message { background: #fff; border: 1px solid #e5e7eb; "
                "border-radius: 8px; padding: 16px 18px; margin-bottom: 14px; }\n"
            )
            handle.write(
                "    .message { border-left: 4px solid #9ca3af; white-space: pre-wrap; "
                "word-break: break-word; }\n"
            )
            handle.write("    .user { border-left-color: #2563eb; }\n")
            handle.write("    .assistant { border-left-color: #16a34a; }\n")
            handle.write("    .developer { border-left-color: #7c3aed; }\n")
            handle.write("    .reasoning { border-left-color: #6b7280; }\n")
            handle.write("    .tool_use { border-left-color: #d97706; }\n")
            handle.write("    .tool_result { border-left-color: #dc2626; }\n")
            handle.write("    .web_search { border-left-color: #0891b2; }\n")
            handle.write("    .role { font-weight: 700; margin-bottom: 8px; }\n")
            handle.write("  </style>\n")
            handle.write("</head>\n<body>\n")
            handle.write("  <header>\n")
            handle.write("    <h1>Codex Conversation Log</h1>\n")
            handle.write(f"    <p>Session ID: {html.escape(session_id)}</p>\n")
            handle.write(f"    <p>Date: {html.escape((date_str + ' ' + time_str).strip())}</p>\n")
            handle.write(f"    <p>Messages: {len(messages)}</p>\n")
            handle.write("  </header>\n")

            for message in messages:
                css_class = safe_filename_token(message.role, "message")
                role = EXPORT_ROLE_TITLES.get(message.role, message.role).lstrip("# ").strip()
                handle.write(f"  <section class=\"message {html.escape(css_class)}\">\n")
                handle.write(f"    <div class=\"role\">{html.escape(role)}</div>\n")
                handle.write(f"    {html.escape(message.content)}\n")
                handle.write("  </section>\n")

            handle.write("</body>\n</html>\n")

        return output_path

    def save_conversation(
        self,
        messages: Sequence[Message],
        session_id: str,
        fmt: str = "markdown",
        session_timestamp: str = "",
    ) -> Optional[Path]:
        if fmt == "markdown":
            return self.save_as_markdown(messages, session_id, session_timestamp)
        if fmt == "json":
            return self.save_as_json(messages, session_id, session_timestamp)
        if fmt == "html":
            return self.save_as_html(messages, session_id, session_timestamp)

        print(f"Unsupported format: {fmt}")
        return None

    def extract_multiple(
        self,
        sessions: Sequence[Path],
        indices: Sequence[int],
        fmt: str = "markdown",
        detailed: bool = False,
    ) -> Tuple[int, int]:
        success = 0
        total = len(indices)

        for index in indices:
            if index < 0 or index >= len(sessions):
                print(f"Invalid session number: {index + 1}")
                continue

            session_path = sessions[index]
            messages, meta = self.extract_conversation(session_path, detailed=detailed)
            if not messages:
                print(f"Skipped session {index + 1}: no conversation messages found")
                continue

            output_path = self.save_conversation(
                messages,
                session_id=meta.session_id or session_path.stem,
                fmt=fmt,
                session_timestamp=meta.timestamp,
            )
            if output_path is None:
                continue

            success += 1
            print(f"{success}/{total}: {output_path} ({len(messages)} messages)")

        return success, total


class ConversationSearcher:
    """Full-text search across Codex sessions."""

    def __init__(self, extractor: CodexConversationExtractor) -> None:
        self.extractor = extractor

    @staticmethod
    def parse_date(value: str) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return None

    def search(
        self,
        query: str,
        mode: str = "smart",
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        speaker_filter: Optional[str] = None,
        case_sensitive: bool = False,
        max_results: int = 30,
    ) -> List[SearchResult]:
        results: List[SearchResult] = []
        regex: Optional[re.Pattern[str]] = None
        normalized_query = query if case_sensitive else query.lower()

        if mode == "regex":
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                regex = re.compile(query, flags)
            except re.error as exc:
                print(f"Invalid regex: {exc}")
                return []

        for session_path in self.extractor.find_sessions():
            messages, _meta = self.extractor.extract_conversation(session_path, detailed=False)
            for message in messages:
                if message.role not in {"user", "assistant"}:
                    continue

                speaker = "human" if message.role == "user" else "assistant"
                if speaker_filter and speaker_filter != speaker:
                    continue

                message_dt = parse_iso_datetime(message.timestamp)
                if message_dt and date_from and message_dt.date() < date_from.date():
                    continue
                if message_dt and date_to and message_dt.date() > date_to.date():
                    continue

                content = message.content
                if regex:
                    matched = bool(regex.search(content))
                else:
                    haystack = content if case_sensitive else content.lower()
                    matched = normalized_query in haystack

                if matched:
                    results.append(
                        SearchResult(
                            file_path=session_path,
                            speaker=speaker,
                            matched_content=compact_text(content, limit=160),
                            timestamp=message.timestamp,
                        )
                    )
                    if len(results) >= max_results:
                        return results

        return results


def parse_session_indices(value: str) -> List[int]:
    indices: List[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            indices.append(int(token) - 1)
        except ValueError:
            print(f"Invalid session number: {token}")
    return indices


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Codex CLI conversations from JSONL sessions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  codex-extract --list
  codex-extract --extract 1
  codex-extract --recent 5 --format markdown
  codex-extract --search "deployment"
  codex-extract --sessions-dir ./fixtures --all --format json
""",
    )
    parser.add_argument("--list", action="store_true", help="List available sessions")
    parser.add_argument("--extract", type=str, help="Extract session numbers, comma-separated")
    parser.add_argument("--recent", type=int, default=0, help="Extract N most recent sessions")
    parser.add_argument("--all", action="store_true", help="Extract all sessions")
    parser.add_argument("--output", type=str, help="Output directory (default: ./codex-logs)")
    parser.add_argument("--limit", type=int, help="Limit rows shown by --list")
    parser.add_argument(
        "--sessions-dir",
        type=str,
        help="Codex sessions directory (default: ~/.codex/sessions)",
    )
    parser.add_argument("--search", type=str, help="Search conversations for text")
    parser.add_argument("--search-regex", type=str, help="Search conversations with regex")
    parser.add_argument("--search-date-from", type=str, help="Filter search from YYYY-MM-DD")
    parser.add_argument("--search-date-to", type=str, help="Filter search to YYYY-MM-DD")
    parser.add_argument(
        "--search-speaker",
        choices=["human", "assistant", "both"],
        default="both",
        help="Filter search by speaker",
    )
    parser.add_argument("--case-sensitive", action="store_true", help="Use case-sensitive search")
    parser.add_argument(
        "--format",
        choices=["markdown", "json", "html"],
        default="markdown",
        help="Export format",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Include reasoning summaries and tool calls",
    )
    parser.add_argument(
        "--no-redact-local-paths",
        action="store_true",
        help="Keep local home-directory paths in exported content",
    )
    return parser


def build_extractor(args: argparse.Namespace) -> CodexConversationExtractor:
    sessions_dir = Path(args.sessions_dir).expanduser() if args.sessions_dir else None
    output_dir = Path(args.output).expanduser() if args.output else None
    return CodexConversationExtractor(
        output_dir=output_dir,
        sessions_dir=sessions_dir,
        redact_local_paths=not args.no_redact_local_paths,
    )


def run_search(args: argparse.Namespace, extractor: CodexConversationExtractor) -> int:
    query = args.search_regex if args.search_regex else args.search
    if not query:
        return 0

    date_from = ConversationSearcher.parse_date(args.search_date_from or "")
    if args.search_date_from and date_from is None:
        print(f"Invalid --search-date-from value: {args.search_date_from}")
        return 2

    date_to = ConversationSearcher.parse_date(args.search_date_to or "")
    if args.search_date_to and date_to is None:
        print(f"Invalid --search-date-to value: {args.search_date_to}")
        return 2

    speaker_filter = None if args.search_speaker == "both" else args.search_speaker
    mode = "regex" if args.search_regex else "smart"
    searcher = ConversationSearcher(extractor)
    results = searcher.search(
        query=query,
        mode=mode,
        date_from=date_from,
        date_to=date_to,
        speaker_filter=speaker_filter,
        case_sensitive=args.case_sensitive,
        max_results=50,
    )

    if not results:
        print("No matches found.")
        return 1

    print(f"\nFound {len(results)} matches")
    grouped: Dict[Path, List[SearchResult]] = {}
    for result in results:
        grouped.setdefault(result.file_path, []).append(result)

    for index, (file_path, file_results) in enumerate(grouped.items(), 1):
        first = file_results[0]
        print(f"\n{index}. {file_path.name} ({len(file_results)} matches)")
        print(f"   {first.speaker}: {first.matched_content}")

    return 0


def run_export(args: argparse.Namespace, extractor: CodexConversationExtractor) -> int:
    sessions = extractor.find_sessions()
    if not sessions:
        print(f"No Codex sessions found in {extractor.sessions_dir}")
        return 1

    if args.extract:
        indices = parse_session_indices(args.extract)
        if not indices:
            print("No valid session indices provided")
            return 2
    elif args.recent:
        indices = list(range(min(args.recent, len(sessions))))
    elif args.all:
        indices = list(range(len(sessions)))
    else:
        return 0

    print(f"\nExtracting {len(indices)} session(s) as {args.format}")
    if args.detailed:
        print("Including reasoning summaries and tool calls")

    success, total = extractor.extract_multiple(
        sessions,
        indices,
        fmt=args.format,
        detailed=args.detailed,
    )
    print(f"\nExtracted {success}/{total} sessions")
    return 0 if success else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    extractor = build_extractor(args)

    if args.search or args.search_regex:
        return run_search(args, extractor)

    if args.list or (not args.extract and not args.all and not args.recent):
        sessions = extractor.list_recent_sessions(args.limit)
        if sessions and not args.list:
            print("\nExport with: codex-extract --extract <number>")
        return 0 if sessions else 1

    return run_export(args, extractor)


if __name__ == "__main__":
    raise SystemExit(main())
