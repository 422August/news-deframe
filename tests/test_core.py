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


def test_clean_article_text_strips_browser_and_update_banners() -> None:
    from news_deframe.parser.article_loader import clean_article_text

    raw = (
        "為達最佳瀏覽效果，建議使用 Chrome、Firefox 或 Microsoft Edge 的瀏覽器。\n"
        "首次上稿 19:57更新時間 22:30 新增周雪帳房、楊繡惠嫂嫂等人照片\n"
        "台南市南鯤鯓代天府萬善堂的大金爐昨晚發生命案，警方正追查死者身分。"
    )
    cleaned = clean_article_text(raw)
    assert "瀏覽器" not in cleaned
    assert "首次上稿" not in cleaned
    assert "南鯤鯓代天府萬善堂的大金爐昨晚發生命案" in cleaned


def test_zh_predicate_rejects_unsegmented_clause_tokens() -> None:
    from news_deframe.parser.predicate_normalization import is_valid_predicate_token

    assert is_valid_predicate_token(None, "突然雙腳露", lang="zh") is False
    assert is_valid_predicate_token(None, "驚見", lang="zh") is True
    assert is_valid_predicate_token(None, "燒毀", lang="zh") is True


def test_participant_span_drops_noncontiguous_gap_instead_of_stitching() -> None:
    from news_deframe.parser.svo import _collect_participant_span

    class _MockTok:
        def __init__(self, i: int, text: str, pos: str, dep: str) -> None:
            self.i = i
            self.text = text
            self.text_with_ws = text
            self.pos_ = pos
            self.dep_ = dep
            self.ent_type_ = ""
            self.children: list[_MockTok] = []
            self.subtree: list[_MockTok] = []
            self.doc = None
            self.head = self

    t0 = _MockTok(0, "南鯤", "PROPN", "compound:nn")
    t1 = _MockTok(1, "鯓代", "ADP", "case")
    t2 = _MockTok(2, "天府", "PROPN", "nsubj")
    doc = [t0, t1, t2]
    for t in doc:
        t.doc = doc
    t2.children = [t0, t1]

    span = _collect_participant_span(t2)
    assert span == "天府"


def test_repair_zh_token_boundaries_merges_multi_token_ner_span() -> None:
    from news_deframe.parser.spacy_loader import _repair_zh_token_boundaries

    class _Tok:
        def __init__(self, i: int, text: str, ws: str = "", pos: str = "PROPN") -> None:
            self.i = i
            self.text = text
            self.whitespace_ = ws
            self.pos_ = pos
            self.like_num = False

    class _Ent:
        def __init__(self, text: str, label: str) -> None:
            self.text = text
            self.label_ = label

    class _Doc:
        def __init__(self, toks: list[_Tok], ents: list[_Ent]) -> None:
            self._toks = toks
            self.ents = ents

        def __iter__(self):
            return iter(self._toks)

    doc = _Doc(
        [_Tok(0, "南鲲"), _Tok(1, "鯓"), _Tok(2, "代天府", " "), _Tok(3, "发生", pos="VERB")],
        [_Ent("南鲲鯓代天府", "LOC")],
    )
    repaired = _repair_zh_token_boundaries(doc)
    assert repaired is not None
    words, spaces = repaired
    assert words == ["南鲲鯓代天府", "发生"]
    assert spaces == [True, False]


def test_cluster_news_events_splits_incoherent_components() -> None:
    from datetime import datetime, timezone
    import numpy as np
    from scripts.fetch_and_cluster import RawNewsItem, _split_incoherent_cluster

    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    it0 = RawNewsItem(
        title="虐死女信徒！「九天玄女」周雪收押禁見",
        lead="",
        source="自由時報",
        url="https://example.com/1",
        published_at=now,
        entities=["九天玄女"],
    )
    it1 = RawNewsItem(
        title="悍將林岳谷遭爆劈腿、借貸！富邦球團回應",
        lead="",
        source="NOWnews",
        url="https://example.com/2",
        published_at=now,
        entities=["林岳谷"],
    )
    it2 = RawNewsItem(
        title="中職／林岳谷被爆劈腿欠錢 富邦悍將回應了",
        lead="",
        source="TVBS",
        url="https://example.com/3",
        published_at=now,
        entities=["林岳谷"],
    )
    # Deliberately close embedding (0.67) between unrelated murder and baseball items
    sim = np.array(
        [
            [1.0, 0.67, 0.66],
            [0.67, 1.0, 0.85],
            [0.66, 0.85, 1.0],
        ],
        dtype=np.float32,
    )
    comps = _split_incoherent_cluster([0, 1, 2], [it0, it1, it2], sim)
    assert len(comps) == 2
    sizes = sorted(len(c) for c in comps)
    assert sizes == [1, 2]

