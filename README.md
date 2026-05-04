# Codex Conversation Extractor

Export Codex CLI sessions from `~/.codex/sessions` into readable Markdown, JSON, or HTML logs.

## Usage

```bash
python3 codex_extract.py --list
python3 codex_extract.py --extract 1
python3 codex_extract.py --recent 5 --format markdown
python3 codex_extract.py --search "deployment"
```

Outputs go to `./codex-logs` by default. Local home-directory paths are redacted to `~` unless `--no-redact-local-paths` is set.

## Details

- Parses Codex JSONL session files without third-party dependencies.
- Exports clean user/assistant transcripts by default.
- Supports `--detailed` exports for reasoning summaries and tool calls.
- Includes simple full-text and regex search across saved sessions.
