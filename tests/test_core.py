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


def test_clean_article_text_strips_leading_agency_datelines() -> None:
    from news_deframe.parser.article_loader import clean_article_text

    raw = (
        "（中央社紐約29日綜合外電報導）華爾街日報今天報導某科技公司進展。\n"
        "【記者王志弘／台南報導】南鯤鯓代天府萬善堂的大金爐昨晚發生命案。"
    )
    cleaned = clean_article_text(raw)
    assert "中央社" not in cleaned
    assert "綜合外電" not in cleaned
    assert "記者王志弘" not in cleaned
    assert cleaned.startswith("華爾街日報今天報導")
    assert "南鯤鯓代天府萬善堂的大金爐昨晚發生命案" in cleaned


def test_is_eligible_news_item_filters_opinions_and_non_news() -> None:
    from scripts.fetch_and_cluster import _is_eligible_news_item

    assert _is_eligible_news_item("自由廣場》﹙林保華專欄﹚評論文章", "自由時報", "https://news.ltn.com.tw/1") is False
    assert _is_eligible_news_item("社論》今日評論標題", "聯合新聞網", "https://udn.com/1") is False
    assert _is_eligible_news_item("某公司發表最新聲明", "OpenAI", "https://openai.com/blog") is False
    assert _is_eligible_news_item("立法院今日審議法案", "中央社", "https://cna.com.tw/1") is True


def test_filter_syndicated_portal_reprints_prevents_fake_triplets() -> None:
    from datetime import datetime, timezone
    from scripts.fetch_and_cluster import RawNewsItem, _filter_syndicated_portal_reprints

    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    cna = RawNewsItem("立法院三讀通過能源相關法案條文", "", "中央社", "https://cna.com.tw/1", now)
    ltn = RawNewsItem("能源條文三讀！立院表決過關", "", "自由時報", "https://ltn.com.tw/1", now)
    yahoo_reprint = RawNewsItem("立法院三讀通過能源相關法案條文", "", "Yahoo奇摩新聞", "https://yahoo.com/1", now)
    udn = RawNewsItem("立法院三讀修正能源規定 朝野回應", "", "聯合新聞網", "https://udn.com/1", now)

    # 2 original outlets + 1 verbatim Yahoo reprint must NOT reach min_sources=3
    assert _filter_syndicated_portal_reprints([cna, ltn, yahoo_reprint], min_sources=3) == []
    # 3 distinct original outlets pass cleanly (and exact Yahoo copy of CNA is stripped)
    res = _filter_syndicated_portal_reprints([cna, ltn, udn, yahoo_reprint], min_sources=3)
    assert [it.source for it in res] == ["中央社", "自由時報", "聯合新聞網"]


def test_is_coherent_analyzed_event_rejects_disconnected_zero_shared_claim() -> None:
    from scripts.fetch_and_cluster import _is_coherent_analyzed_event

    bad_ev = {
        "metrics": {"shared_claim_count": 0},
        "articles": [
            {"title": "台中第三家好市多選址確定", "lead": "盧秀燕表示落腳台中精機廠區。"},
            {"title": "王永慶故鄉祖厝首度亮相", "lead": "新店文史館推出家族特展。"},
            {"title": "台積電擴美廠動土葉俊顯赴美", "lead": "亞利桑那州新廠加速擴產。"},
        ],
    }
    good_zero_claim_ev = {
        "metrics": {"shared_claim_count": 0},
        "articles": [
            {"title": "發票千萬獎開出20張", "lead": "財政部公布9-10月特別獎中獎清冊。"},
            {"title": "4張千萬發票還沒人領 最低花10元中獎", "lead": "財政部賦稅署提醒民眾對獎。"},
            {"title": "僅花4元外送費抱走千萬 特別獎開出20張", "lead": "財政部表示領獎期限至明年。"},
        ],
    }
    assert _is_coherent_analyzed_event(bad_ev) is False
    assert _is_coherent_analyzed_event(good_zero_claim_ev) is True


def test_normalize_url_preserves_id_query_and_strips_tracking() -> None:
    from scripts.fetch_and_cluster import normalize_url

    rti_1 = normalize_url("https://www.rti.org.tw/news?uid=3&pid=1055737&utm_source=rss")
    rti_2 = normalize_url("https://www.rti.org.tw/news?pid=1055738&uid=3")
    assert rti_1 != rti_2
    assert "utm_source" not in rti_1
    assert "pid=1055737" in rti_1 and "uid=3" in rti_1

    setn = normalize_url("https://www.setn.com/News.aspx?NewsID=1&utm_source=rss&fbclid=xyz")
    assert setn == "https://www.setn.com/News.aspx?NewsID=1"

    gn = normalize_url("https://news.google.com/rss/articles/ABC?oc=5")
    assert gn == "https://news.google.com/rss/articles/ABC"


def test_normalize_source_name_lang_and_word_boundary() -> None:
    assert normalize_source_name("Yahoo News", lang="en") == "Yahoo News"
    assert normalize_source_name("Yahoo Finance", lang="en") == "Yahoo Finance"
    assert normalize_source_name("Japan Times", lang="en") == "Japan Times"
    assert normalize_source_name("BBC", lang="en") == "BBC News"
    assert normalize_source_name("BBC", lang="zh") == "BBC中文"
    assert normalize_source_name("TechNews 科技新報", lang="zh") == "科技新報"
    assert normalize_source_name("TVBS新聞", lang="zh") == "TVBS"
    assert normalize_source_name("鏡週刊Mirror Media", lang="zh") == "鏡週刊"
    assert normalize_source_name("CNA中央社", lang="zh") == "中央社"


def test_build_cluster_search_query_extracts_specific_terms() -> None:
    from datetime import datetime, timezone
    from scripts.fetch_and_cluster import RawNewsItem, _build_cluster_search_query

    now = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
    cluster = [
        RawNewsItem(
            title="33年黨齡面臨二度開除！嘉義縣議員黃榮利宣布退出民進黨",
            lead="",
            source="自由時報",
            url="https://news.ltn.com.tw/1",
            published_at=now,
            entities=["黃榮利", "嘉義縣", "民進黨"],
        ),
        RawNewsItem(
            title="就職前夕 綠營嘉義縣資深議員黃榮利拋「退黨」震撼彈 控黨部淪派系掌控",
            lead="",
            source="中時新聞網",
            url="https://www.chinatimes.com/1",
            published_at=now,
            entities=["黃榮利", "嘉義縣"],
        ),
        RawNewsItem(
            title="資深議員黃榮利突「宣布退黨」！ 就職前夕斷開33年黨齡",
            lead="",
            source="ETtoday",
            url="https://www.ettoday.net/1",
            published_at=now,
            entities=["黃榮利"],
        ),
        RawNewsItem(
            title="嘉義縣資深議員黃榮利宣布退黨 控民進黨地方黨部淪派系掌控",
            lead="",
            source="聯合新聞網",
            url="https://udn.com/1",
            published_at=now,
            entities=["黃榮利", "嘉義縣", "民進黨"],
        ),
    ]
    query = _build_cluster_search_query(cluster, lang="zh", hours=12)
    assert "黃榮利" in query
    assert ("退黨" in query or "嘉義縣" in query)
    assert query.endswith("when:1d")


def test_expand_clusters_via_google_news_adds_relevant_and_rejects_unrelated() -> None:
    from datetime import datetime, timezone
    import numpy as np
    from scripts.fetch_and_cluster import RawNewsItem, expand_clusters_via_google_news

    now = datetime(2026, 12, 25, 2, 0, tzinfo=timezone.utc)
    base = [
        RawNewsItem("嘉義縣資深議員黃榮利宣布退黨", "", "聯合新聞網", "https://udn.com/1", now, entities=["黃榮利", "嘉義縣"]),
        RawNewsItem("資深議員黃榮利宣布退出民進黨", "", "自由時報", "https://ltn.com.tw/1", now, entities=["黃榮利", "民進黨"]),
        RawNewsItem("黃榮利突宣布退黨 斷開33年黨齡", "", "ETtoday", "https://ettoday.net/1", now, entities=["黃榮利"]),
    ]

    def fake_search(query: str, lang: str) -> list[RawNewsItem]:
        return [
            RawNewsItem("黃榮利怒退民進黨 轟黨部淪派系掌控", "", "TVBS", "https://tvbs.com.tw/1", now),
            RawNewsItem("綠營黃榮利宣布退黨 控派系掌控", "", "東森新聞", "https://ebc.net.tw/1", now),
            RawNewsItem("嘉義縣資深議員黃榮利宣布退黨", "", "Yahoo奇摩新聞", "https://yahoo.com/reprint", now),
            RawNewsItem("黃榮利退黨 民視追蹤後續", "", "民視", "https://ftv.com.tw/1", now),
            RawNewsItem("黃榮利退黨 太報專訪", "", "太報", "https://taisounds.com/1", now),
            RawNewsItem("今日天氣濕冷 台北低溫下探12度", "", "三立新聞網", "https://setn.com/weather", now),
        ]

    def fake_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "天氣" in t:
                vecs.append([0.0, 1.0])
            else:
                vecs.append([1.0, 0.0])
        return np.array(vecs, dtype=np.float32)

    expanded = expand_clusters_via_google_news(
        [base],
        now=now,
        hours=12,
        lang="zh",
        max_outlets_per_event=5,
        request_delay=0.0,
        embed_fn=fake_embed,
        fetch_search_fn=fake_search,
    )
    assert len(expanded) == 1
    sources = {it.source for it in expanded[0]}
    assert len(expanded[0]) == 5  # capped at max_outlets_per_event=5
    assert "三立新聞網" not in sources  # unrelated weather article rejected
    assert "Yahoo奇摩新聞" not in sources  # verbatim portal reprint rejected
    assert {"聯合新聞網", "自由時報", "ETtoday"}.issubset(sources)


def test_merge_day_events_unions_articles_and_preserves_slug() -> None:
    from scripts.fetch_and_cluster import _merge_day_events

    existing_ev = {
        "event_id": "2026-12-25-huang-abc123",
        "slug": "2026-12-25-huang-abc123",
        "date": "2026-12-25",
        "updated_at": "2026-12-25T05:00:00+08:00",
        "headline": "嘉義縣資深議員黃榮利宣布退黨 控民進黨地方黨部淪派系掌控",
        "key_entities": ["黃榮利", "嘉義縣", "民進黨"],
        "source_count": 3,
        "articles": [
            {"source": "聯合新聞網", "title": "黃榮利宣布退黨", "lead": "導言1", "url": "https://udn.com/1", "published_at": "2026-12-25T01:00:00+08:00"},
            {"source": "自由時報", "title": "嘉義議員黃榮利退黨", "lead": "導言2", "url": "https://ltn.com.tw/1", "published_at": "2026-12-25T01:05:00+08:00"},
            {"source": "ETtoday", "title": "黃榮利斷開33年黨齡", "lead": "導言3", "url": "https://ettoday.net/1", "published_at": "2026-12-25T01:10:00+08:00"},
        ],
    }
    new_ev = {
        "event_id": "2026-12-25-huang-new999",
        "slug": "2026-12-25-huang-new999",
        "date": "2026-12-25",
        "updated_at": "2026-12-25T18:00:00+08:00",
        "headline": "嘉義縣資深議員黃榮利宣布退黨 控地方黨部淪派系掌控",
        "key_entities": ["黃榮利", "嘉義縣", "黨部"],
        "source_count": 3,
        "articles": [
            {"source": "聯合新聞網", "title": "黃榮利宣布退黨", "lead": "導言1", "url": "https://udn.com/1", "published_at": "2026-12-25T01:00:00+08:00"},
            {"source": "TVBS新聞", "title": "黃榮利轟黨部淪派系掌控退黨", "lead": "導言4", "url": "https://tvbs.com.tw/1", "published_at": "2026-12-25T09:00:00+08:00"},
            {"source": "東森新聞", "title": "黃榮利怒退民進黨", "lead": "導言5", "url": "https://ebc.net.tw/1", "published_at": "2026-12-25T10:00:00+08:00"},
        ],
    }

    called: list[int] = []

    def fake_reanalyze(articles: list[dict], base_ev: dict) -> dict:
        called.append(len(articles))
        return {
            **base_ev,
            "slug": "should-be-overwritten",
            "event_id": "should-be-overwritten",
            "source_count": len(articles),
            "sources": [a["source"] for a in articles],
            "articles": articles,
        }

    merged = _merge_day_events([existing_ev], [new_ev], lang="zh", reanalyze_fn=fake_reanalyze)
    assert len(merged) == 1
    assert called == [5]
    assert merged[0]["slug"] == "2026-12-25-huang-abc123"
    assert merged[0]["event_id"] == "2026-12-25-huang-abc123"
    assert merged[0]["source_count"] == 5
    assert set(merged[0]["sources"]) == {"聯合新聞網", "自由時報", "ETtoday", "TVBS", "東森新聞"}


def test_split_incoherent_cluster_blocks_generic_party_and_office_bridging() -> None:
    from datetime import datetime, timezone
    import numpy as np
    from scripts.fetch_and_cluster import RawNewsItem, _split_incoherent_cluster

    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    changhua_1 = RawNewsItem("彰化議長確定變天！許原龍勝出 謝典霖無緣六連霸", "", "中天新聞網", "https://example.com/1", now, entities=["彰化", "許原龍", "國民黨", "議長"])
    changhua_2 = RawNewsItem("民進黨助攻！國民黨許原龍31票奪得彰化縣議長", "", "鏡週刊", "https://example.com/2", now, entities=["彰化", "許原龍", "民進黨", "國民黨", "議長"])
    penghu = RawNewsItem("國民黨失守澎湖議會龍頭！無黨籍藍凱元扶正 許國政當選副議長", "", "民視", "https://example.com/3", now, entities=["澎湖", "藍凱元", "國民黨", "議長"])
    kaohsiung = RawNewsItem("創合併後歷史！康裕成39票連任高市議長", "", "三立新聞網", "https://example.com/4", now, entities=["康裕成", "民進黨", "議長"])

    # Moderate similarity between different county speaker races, high similarity within Changhua
    sim = np.array(
        [
            [1.00, 0.80, 0.65, 0.62],
            [0.80, 1.00, 0.66, 0.64],
            [0.65, 0.66, 1.00, 0.63],
            [0.62, 0.64, 0.63, 1.00],
        ],
        dtype=np.float32,
    )
    comps = _split_incoherent_cluster([0, 1, 2, 3], [changhua_1, changhua_2, penghu, kaohsiung], sim)
    assert sorted(len(c) for c in comps) == [1, 1, 2]


def test_extract_lead_paragraphs_skips_cookie_banner_and_uses_og_description() -> None:
    from scripts.fetch_and_cluster import extract_lead_paragraphs

    html = (
        '<html><head>'
        '<meta property="og:description" content="檢調今天針對涉貪案件發動第二波搜索，約談相關承辦人員到案說明。">'
        '</head><body><article>'
        '<p>本網站使用Cookie以便為您提供更優質的使用體驗，若您點擊下方同意或繼續瀏覽本網站，即表示您同意我們的Cookie政策。</p>'
        '<p>關於壹電視 RSS 隱私權政策 IWIN網路內容防護機構 人才招募</p>'
        '</article></body></html>'
    )
    lead = extract_lead_paragraphs(html, title="涉貪案件第二波搜索")
    assert "Cookie" not in lead
    assert "RSS" not in lead
    assert "檢調今天針對涉貪案件發動第二波搜索" in lead


def test_clean_rss_title_strips_multilayer_channel_and_outlet_suffixes() -> None:
    t1, s1 = clean_rss_title(
        "寒流強勢南下！衛星雲圖驚見「冷平流雲街」 專家示警：午後快速降溫 | 生活 | CTWANT",
        default_source="CTWANT",
    )
    assert t1 == "寒流強勢南下！衛星雲圖驚見「冷平流雲街」 專家示警：午後快速降溫"
    assert s1 == "CTWANT"

    t2, s2 = clean_rss_title(
        "基層安心過年 中市約聘僱人員契約延長3個月 | 青年日報",
        default_source="青年日報",
    )
    assert t2 == "基層安心過年 中市約聘僱人員契約延長3個月"
    assert s2 == "青年日報"

    t3, _ = clean_rss_title(
        "阿波羅8號意外拍下中國氫彈試爆近60年後AI揭開謎團| 科技",
        default_source="聯合新聞網",
    )
    assert t3 == "阿波羅8號意外拍下中國氫彈試爆近60年後AI揭開謎團"

    t4, _ = clean_rss_title(
        "副議長跑票投兒子民眾黨陳世軒陳明義：是為落實藍白合| 2026九合一選舉",
        default_source="聯合新聞網",
    )
    assert t4 == "副議長跑票投兒子民眾黨陳世軒陳明義：是為落實藍白合"


def test_is_eligible_news_item_rejects_micro_greeting_titles() -> None:
    from scripts.fetch_and_cluster import _is_eligible_news_item

    assert _is_eligible_news_item("聖誕節快 樂🥳", "NOWnews", "https://nownews.com/1") is False
    assert _is_eligible_news_item("Hi!", "BBC News", "https://bbc.com/1", lang="en") is False
    assert _is_eligible_news_item("立法院今日審議法案", "中央社", "https://cna.com.tw/1") is True
    assert _is_eligible_news_item("Trump signs new trade order", "Reuters", "https://reuters.com/1", lang="en") is True


def test_outlet_priority_tier_prefers_mainstream_over_domain_sites() -> None:
    from scripts.fetch_and_cluster import _outlet_priority_tier

    assert _outlet_priority_tier("中央社", lang="zh") > _outlet_priority_tier("觀傳媒", lang="zh")
    assert _outlet_priority_tier("觀傳媒", lang="zh") > _outlet_priority_tier("www.5news.com.hk", lang="zh")
    assert _outlet_priority_tier("聯合新聞網", lang="zh") > _outlet_priority_tier("Yahoo奇摩新聞", lang="zh")
    assert _outlet_priority_tier("BBC News", lang="en") > _outlet_priority_tier("Howl.link", lang="en")


