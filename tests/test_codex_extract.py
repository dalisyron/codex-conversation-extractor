import json
import tempfile
import unittest
from pathlib import Path

from codex_extract import CodexConversationExtractor, ConversationSearcher


def write_session(path: Path) -> None:
    records = [
        {
            "type": "session_meta",
            "payload": {
                "id": "session-12345678",
                "cwd": str(Path.home() / "project"),
                "timestamp": "2026-01-02T03:04:05Z",
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-01-02T03:04:06Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"read {Path.home()}/notes"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-01-02T03:04:07Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-01-02T03:04:08Z",
            "payload": {
                "type": "function_call",
                "name": "shell",
                "call_id": "call-1",
                "arguments": {"cmd": f"ls {Path.home()}"},
            },
        },
    ]
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


class CodexExtractorTests(unittest.TestCase):
    def test_extract_redacts_home_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            session = root / "session.jsonl"
            write_session(session)
            extractor = CodexConversationExtractor(
                sessions_dir=root,
                output_dir=root / "out",
            )

            messages, meta = extractor.extract_conversation(session)

            self.assertEqual(meta.cwd, "~/project")
            self.assertEqual(len(messages), 2)
            self.assertNotIn(str(Path.home()), messages[0].content)
            self.assertEqual(messages[0].content, "read ~/notes")

    def test_detailed_export_includes_tool_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            session = root / "session.jsonl"
            write_session(session)
            extractor = CodexConversationExtractor(
                sessions_dir=root,
                output_dir=root / "out",
            )

            messages, meta = extractor.extract_conversation(session, detailed=True)
            output_path = extractor.save_as_json(messages, meta.session_id, meta.timestamp)

            self.assertIsNotNone(output_path)
            assert output_path is not None
            exported = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(exported["message_count"], 3)
            self.assertEqual(exported["messages"][2]["role"], "tool_use")
            self.assertNotIn(str(Path.home()), output_path.read_text(encoding="utf-8"))

    def test_search_finds_redacted_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            session = root / "session.jsonl"
            write_session(session)
            extractor = CodexConversationExtractor(
                sessions_dir=root,
                output_dir=root / "out",
            )
            searcher = ConversationSearcher(extractor)

            results = searcher.search("notes")

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].speaker, "human")


if __name__ == "__main__":
    unittest.main()
