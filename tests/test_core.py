"""Lightweight unit, schema, security, and smoke tests (no GPU/heavy model required)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from news_deframe.ui import server as ui_server  # noqa: E402
from scripts.fetch_and_cluster import (  # noqa: E402
    _is_same_day_duplicate,
    clean_rss_title,
    main as fetch_main,
    normalize_source_name,
    validate_snapshot_payload,
)


def test_normalize_source_name_aliases() -> None:
    assert normalize_source_name("中央通訊社") == "中央社"
    assert normalize_source_name("CNA中央社") == "中央社"
    assert normalize_source_name("自由時報電子報") == "自由時報"
    assert normalize_source_name("中時電子報") == "中時新聞網"


def test_clean_rss_title_splits_source_suffix() -> None:
    title, source = clean_rss_title("某項重要法案今日三讀通過 - 中央社 CNA", default_source="Google News")
    assert title == "某項重要法案今日三讀通過"
    assert source == "中央社"


def test_is_same_day_duplicate_detects_matching_event() -> None:
    ev_a = {"headline": "立法院三讀通過能源相關修正案", "key_entities": ["立法院", "經濟部"]}
    ev_b = {"headline": "立法院今日三讀通過能源相關修正案", "key_entities": ["立法院", "台電"]}
    ev_c = {"headline": "台北捷運夜間維修公告", "key_entities": ["北捷", "台北市政府"]}
    assert _is_same_day_duplicate(ev_a, ev_b) is True
    assert _is_same_day_duplicate(ev_a, ev_c) is False


def test_committed_data_matches_snapshot_schema() -> None:
    events_file = _ROOT / "data" / "events.json"
    if not events_file.exists():
        pytest.skip("data/events.json not present")
    payload = json.loads(events_file.read_text(encoding="utf-8"))
    errors = validate_snapshot_payload(payload)
    assert errors == [], f"Schema errors in data/events.json: {errors}"


def test_seed_sample_smoke(tmp_path: Path) -> None:
    out_file = tmp_path / "events.json"
    archive_dir = tmp_path / "archive"
    code = fetch_main(
        [
            "--seed-sample",
            "--date",
            "2026-12-03",
            "--output",
            str(out_file),
            "--archive-dir",
            str(archive_dir),
        ]
    )
    assert code == 0
    assert out_file.exists()
    assert (archive_dir / "2026-12-03.json").exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["event_count"] >= 1
    assert validate_snapshot_payload(payload) == []


class _FakeHandler:
    def __init__(self, headers: dict[str, str], body: bytes) -> None:
        self.headers = headers
        self.rfile = io.BytesIO(body)


def _multipart_body(boundary: str, parts: list[tuple[str, str | None, bytes]]) -> bytes:
    chunks: list[bytes] = []
    for name, filename, data in parts:
        disp = f'form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: {disp}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks)


def test_ui_server_rejects_oversized_upload() -> None:
    headers = {
        "Content-Type": "multipart/form-data; boundary=abc",
        "Content-Length": str(ui_server.MAX_UPLOAD_BYTES + 1),
    }
    with pytest.raises(ui_server._PayloadTooLargeError):
        ui_server._parse_multipart(_FakeHandler(headers, b""))


def test_ui_server_rejects_disallowed_extension_and_binary() -> None:
    body_bad_ext = _multipart_body("b1", [("file_a", "evil.exe", b"hello")])
    with pytest.raises(ValueError, match="Unsupported file type"):
        ui_server._parse_multipart(
            _FakeHandler(
                {"Content-Type": "multipart/form-data; boundary=b1", "Content-Length": str(len(body_bad_ext))},
                body_bad_ext,
            )
        )

    body_binary = _multipart_body("b2", [("file_a", "note.txt", b"abc\x00def")])
    with pytest.raises(ValueError, match="Binary content"):
        ui_server._parse_multipart(
            _FakeHandler(
                {"Content-Type": "multipart/form-data; boundary=b2", "Content-Length": str(len(body_binary))},
                body_binary,
            )
        )


def test_ui_server_rejects_too_many_files() -> None:
    parts = [("files", f"f{i}.txt", b"ok") for i in range(ui_server.MAX_UPLOAD_FILES + 1)]
    body = _multipart_body("b3", parts)
    with pytest.raises(ValueError, match="Too many uploaded files"):
        ui_server._parse_multipart(
            _FakeHandler(
                {"Content-Type": "multipart/form-data; boundary=b3", "Content-Length": str(len(body))},
                body,
            )
        )
