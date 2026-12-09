"""Tests for the llama-server stream parser (run: python -m pytest ai/tests)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llama_chat import sse_data_lines  # noqa: E402


def events(*objs):
    return b"".join(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n" for o in objs)


def test_unicode_line_separators_stay_inside_one_event():
    # U+2028, U+2029 and U+0085 are not escaped by JSON; str.splitlines() used to cut the event there
    final = {"content": "", "stop": True, "prompt": "a b c\x85d"}
    out = [json.loads(d) for d in sse_data_lines([events({"content": "hi"}, final)])]
    assert out == [{"content": "hi"}, final]


def test_events_split_across_network_chunks_and_inside_utf8():
    raw = events({"content": "Grüße   – ok"}, {"content": "", "stop": True})
    chunks = [raw[i:i + 3] for i in range(0, len(raw), 3)]   # cuts lines and multi-byte characters
    out = [json.loads(d) for d in sse_data_lines(chunks)]
    assert out[0]["content"] == "Grüße   – ok" and out[1]["stop"] is True


def test_crlf_done_and_no_trailing_newline():
    raw = b'data: {"content": "x"}\r\n\r\ndata: [DONE]'
    assert list(sse_data_lines([raw])) == ['{"content": "x"}', "[DONE]"]
