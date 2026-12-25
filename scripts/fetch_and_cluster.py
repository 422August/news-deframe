#!/usr/bin/env python3
"""Fetch Taiwan news RSS feeds, cluster into events, and run news-deframe analysis.

Usage
-----
    python scripts/fetch_and_cluster.py \
        --hours 12 --min-sources 3 --distance-threshold 0.34 \
        --max-events 30 --output data/events.json --archive-dir data/archive
"""
from __future__ import annotations

import argparse
import calendar
import concurrent.futures
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import numpy as np

# Ensure src/ is importable when running directly as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from news_deframe.analysis.pipeline import (  # noqa: E402
    EventArticleInput,
    analyze_event_articles,
    parse_article_text,
)
from news_deframe.parser.article_loader import clean_article_text  # noqa: E402
from news_deframe.schemas import ParsedArticle  # noqa: E402

logger = logging.getLogger("fetch_and_cluster")

_TAIPEI_TZ = timezone(timedelta(hours=8))

# ── Taiwan RSS Feed Registry ──────────────────────────────────────────────────

TAIWAN_RSS_FEEDS: list[dict[str, str]] = [
    # Google News Taiwan (General, Nation, Business, World)
    {
        "name": "Google News 台灣焦點",
        "url": "https://news.google.com/rss?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "default_source": "Google News",
    },
    {
        "name": "Google News 台灣",
        "url": "https://news.google.com/rss/headlines/section/topic/NATION?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "default_source": "Google News",
    },
    {
        "name": "Google News 財經",
        "url": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "default_source": "Google News",
    },
    {
        "name": "Google News 國際",
        "url": "https://news.google.com/rss/headlines/section/topic/WORLD?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "default_source": "Google News",
    },
    {
        "name": "Google News 科技",
        "url": "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
        "default_source": "Google News",
    },
    # 中央社 CNA
    {"name": "中央社 政治", "url": "https://feeds.feedburner.com/rsscna/politics", "default_source": "中央社"},
    {"name": "中央社 財經", "url": "https://feeds.feedburner.com/rsscna/finance", "default_source": "中央社"},
    {"name": "中央社 社會", "url": "https://feeds.feedburner.com/rsscna/social", "default_source": "中央社"},
    {"name": "中央社 生活", "url": "https://feeds.feedburner.com/rsscna/lifehealth", "default_source": "中央社"},
    {"name": "中央社 國際", "url": "https://feeds.feedburner.com/rsscna/intworld", "default_source": "中央社"},
    {"name": "中央社 兩岸", "url": "https://feeds.feedburner.com/rsscna/mainland", "default_source": "中央社"},
    # 自由時報 LTN
    {"name": "自由時報 即時", "url": "https://news.ltn.com.tw/rss/all.xml", "default_source": "自由時報"},
    {"name": "自由時報 政治", "url": "https://news.ltn.com.tw/rss/politics.xml", "default_source": "自由時報"},
    {"name": "自由時報 社會", "url": "https://news.ltn.com.tw/rss/society.xml", "default_source": "自由時報"},
    {"name": "自由時報 財經", "url": "https://news.ltn.com.tw/rss/business.xml", "default_source": "自由時報"},
    {"name": "自由時報 生活", "url": "https://news.ltn.com.tw/rss/life.xml", "default_source": "自由時報"},
    {"name": "自由時報 國際", "url": "https://news.ltn.com.tw/rss/world.xml", "default_source": "自由時報"},
    {"name": "自由時報 地方", "url": "https://news.ltn.com.tw/rss/local.xml", "default_source": "自由時報"},
    # ETtoday 新聞雲（即時 + 分類，避免單一 realtime 覆蓋不足 12 小時）
    {"name": "ETtoday 即時", "url": "https://feeds.feedburner.com/ettoday/realtime", "default_source": "ETtoday"},
    {"name": "ETtoday 政治焦點", "url": "https://feeds.feedburner.com/ettoday/news", "default_source": "ETtoday"},
    {"name": "ETtoday 財經", "url": "https://feeds.feedburner.com/ettoday/finance", "default_source": "ETtoday"},
    {"name": "ETtoday 社會", "url": "https://feeds.feedburner.com/ettoday/society", "default_source": "ETtoday"},
    {"name": "ETtoday 國際", "url": "https://feeds.feedburner.com/ettoday/global", "default_source": "ETtoday"},
    {"name": "ETtoday 生活", "url": "https://feeds.feedburner.com/ettoday/lifestyle", "default_source": "ETtoday"},
    # 經濟日報（聯合報系財經/產業/政經）
    {"name": "經濟日報 即時", "url": "https://money.udn.com/rssfeed/news/1001/5588?ch=money", "default_source": "經濟日報"},
    {"name": "經濟日報 產業", "url": "https://money.udn.com/rssfeed/news/1001/5591?ch=money", "default_source": "經濟日報"},
    {"name": "經濟日報 政經", "url": "https://money.udn.com/rssfeed/news/1001/10846?ch=money", "default_source": "經濟日報"},
    # 公視新聞網 PTS（註：中央廣播電台 RTI 與 VOA 在 GitHub Actions 長期失敗，RTI 改由 Google News 搜尋補收）
    {"name": "公視新聞網", "url": "https://news.pts.org.tw/xml/newsfeed.xml", "default_source": "公視"},
    # Yahoo 奇摩新聞（綜合 + 政治 + 財經 + 社會）
    {"name": "Yahoo奇摩新聞", "url": "https://tw.news.yahoo.com/rss", "default_source": "Yahoo奇摩新聞"},
    {"name": "Yahoo奇摩新聞 政治", "url": "https://tw.news.yahoo.com/rss/politics", "default_source": "Yahoo奇摩新聞"},
    {"name": "Yahoo奇摩新聞 財經", "url": "https://tw.news.yahoo.com/rss/finance", "default_source": "Yahoo奇摩新聞"},
    {"name": "Yahoo奇摩新聞 社會", "url": "https://tw.news.yahoo.com/rss/society", "default_source": "Yahoo奇摩新聞"},
    # 新頭殼 Newtalk（全站 + 分類）
    {"name": "新頭殼", "url": "https://newtalk.tw/rss/all", "default_source": "新頭殼"},
    {"name": "新頭殼 政治", "url": "https://newtalk.tw/rss/category/2", "default_source": "新頭殼"},
    {"name": "新頭殼 國際", "url": "https://newtalk.tw/rss/category/1", "default_source": "新頭殼"},
    {"name": "新頭殼 財經", "url": "https://newtalk.tw/rss/category/3", "default_source": "新頭殼"},
    {"name": "新頭殼 社會", "url": "https://newtalk.tw/rss/category/14", "default_source": "新頭殼"},
    # 鏡週刊 Mirror Media
    {"name": "鏡週刊", "url": "https://www.mirrormedia.mg/rss/rss.xml", "default_source": "鏡週刊"},
    # 關鍵評論網 The News Lens
    {"name": "關鍵評論網", "url": "https://feeds.feedburner.com/TheNewsLens", "default_source": "關鍵評論網"},
    # 科技新報 TechNews
    {"name": "科技新報", "url": "https://technews.tw/feed/", "default_source": "科技新報"},
    # 報導者 The Reporter
    {"name": "報導者", "url": "https://www.twreporter.org/a/rss2.xml", "default_source": "報導者"},
    # 天下雜誌 / 遠見雜誌 / 經理人 / iThome / 泛科學 / 苦勞網
    {"name": "天下雜誌", "url": "https://www.cw.com.tw/RSS/cw_content.xml", "default_source": "天下雜誌"},
    {"name": "遠見雜誌", "url": "https://www.gvm.com.tw/rss/", "default_source": "遠見雜誌"},
    {"name": "經理人", "url": "https://www.managertoday.com.tw/rss", "default_source": "經理人"},
    {"name": "iThome", "url": "https://www.ithome.com.tw/rss", "default_source": "iThome"},
    {"name": "泛科學", "url": "https://pansci.asia/feed", "default_source": "泛科學"},
    {"name": "苦勞網", "url": "https://www.coolloud.org.tw/rss.xml", "default_source": "苦勞網"},
    # 國際繁中媒體（BBC / DW / RFI）
    {"name": "BBC中文", "url": "https://feeds.bbci.co.uk/zhongwen/trad/rss.xml", "default_source": "BBC中文"},
    {"name": "DW德國之聲", "url": "https://rss.dw.com/xml/rss-chi-all", "default_source": "德國之聲"},
    {"name": "RFI法廣", "url": "https://www.rfi.fr/tw/rss", "default_source": "法廣RFI"},
]

# ── English RSS Feed Registry (World Politics, Economy & Society; Crawler-Friendly) ──

ENGLISH_RSS_FEEDS: list[dict[str, str]] = [
    # Google News US / World / Business
    {
        "name": "Google News World",
        "url": "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-US&gl=US&ceid=US:en",
        "default_source": "Google News",
    },
    {
        "name": "Google News US",
        "url": "https://news.google.com/rss/headlines/section/topic/NATION?hl=en-US&gl=US&ceid=US:en",
        "default_source": "Google News",
    },
    {
        "name": "Google News Business",
        "url": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en",
        "default_source": "Google News",
    },
    # BBC News
    {"name": "BBC World", "url": "https://feeds.bbci.co.uk/news/world/rss.xml", "default_source": "BBC News"},
    {"name": "BBC Business", "url": "https://feeds.bbci.co.uk/news/business/rss.xml", "default_source": "BBC News"},
    {"name": "BBC Politics", "url": "https://feeds.bbci.co.uk/news/politics/rss.xml", "default_source": "BBC News"},
    # NPR
    {"name": "NPR News", "url": "https://feeds.npr.org/1001/rss.xml", "default_source": "NPR"},
    {"name": "NPR World", "url": "https://feeds.npr.org/1004/rss.xml", "default_source": "NPR"},
    {"name": "NPR Politics", "url": "https://feeds.npr.org/1014/rss.xml", "default_source": "NPR"},
    {"name": "NPR Business", "url": "https://feeds.npr.org/1006/rss.xml", "default_source": "NPR"},
    # Sky News (replaces Guardian RSS which returns HTTP 403)
    {"name": "Sky News World", "url": "https://feeds.skynews.com/feeds/rss/world.xml", "default_source": "Sky News"},
    {"name": "Sky News Politics", "url": "https://feeds.skynews.com/feeds/rss/politics.xml", "default_source": "Sky News"},
    {"name": "Sky News Business", "url": "https://feeds.skynews.com/feeds/rss/business.xml", "default_source": "Sky News"},
    # The Hill & Axios
    {"name": "The Hill", "url": "https://thehill.com/feed/", "default_source": "The Hill"},
    {"name": "Axios", "url": "https://api.axios.com/feed/", "default_source": "Axios"},
    # Al Jazeera English
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml", "default_source": "Al Jazeera"},
    # PBS NewsHour
    {"name": "PBS World", "url": "https://www.pbs.org/newshour/feeds/rss/world", "default_source": "PBS NewsHour"},
    {"name": "PBS Politics", "url": "https://www.pbs.org/newshour/feeds/rss/politics", "default_source": "PBS NewsHour"},
    {"name": "PBS Economy", "url": "https://www.pbs.org/newshour/feeds/rss/economy", "default_source": "PBS NewsHour"},
    # Deutsche Welle (DW) English
    {"name": "DW World", "url": "https://rss.dw.com/rdf/rss-en-world", "default_source": "DW"},
    {"name": "DW Business", "url": "https://rss.dw.com/rdf/rss-en-bus", "default_source": "DW"},
    # France 24
    {"name": "France 24", "url": "https://www.france24.com/en/rss", "default_source": "France 24"},
    # CNBC
    {"name": "CNBC Top News", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114", "default_source": "CNBC"},
    {"name": "CNBC World", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362", "default_source": "CNBC"},
    {"name": "CNBC Economy", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258", "default_source": "CNBC"},
    # CBS News
    {"name": "CBS Politics", "url": "https://www.cbsnews.com/latest/rss/politics", "default_source": "CBS News"},
    {"name": "CBS World", "url": "https://www.cbsnews.com/latest/rss/world", "default_source": "CBS News"},
    {"name": "CBS MoneyWatch", "url": "https://www.cbsnews.com/latest/rss/moneywatch", "default_source": "CBS News"},
    # ABC News
    {"name": "ABC Politics", "url": "https://abcnews.go.com/abcnews/politicsheadlines", "default_source": "ABC News"},
    {"name": "ABC International", "url": "https://abcnews.go.com/abcnews/internationalheadlines", "default_source": "ABC News"},
    # CBC News
    {"name": "CBC World", "url": "https://www.cbc.ca/webfeed/rss/rss-world", "default_source": "CBC News"},
    {"name": "CBC Politics", "url": "https://www.cbc.ca/webfeed/rss/rss-politics", "default_source": "CBC News"},
    {"name": "CBC Business", "url": "https://www.cbc.ca/webfeed/rss/rss-business", "default_source": "CBC News"},
    # Politico
    {"name": "Politico", "url": "https://rss.politico.com/politics-news.xml", "default_source": "Politico"},
]

_ZH_SOURCE_ALIASES: dict[str, str] = {
    "中央通訊社": "中央社",
    "cna": "中央社",
    "中央社即時新聞": "中央社",
    "自由時報電子報": "自由時報",
    "ltn": "自由時報",
    "自由財經": "自由時報",
    "udn 聯合新聞網": "聯合新聞網",
    "聯合報": "聯合新聞網",
    "udn": "聯合新聞網",
    "ettoday新聞雲": "ETtoday",
    "ettoday財經雲": "ETtoday",
    "ettoday ai科技": "ETtoday",
    "ettoday健康雲": "ETtoday",
    "ettoday旅遊雲": "ETtoday",
    "ettoday車雲": "ETtoday",
    "ettoday寵物雲": "ETtoday",
    "自由電子報3c科技": "自由時報",
    "自由電子報汽車頻道": "自由時報",
    "自由健康網": "自由時報",
    "自由軍武頻道": "自由時報",
    "technews 科技新報": "科技新報",
    "technews": "科技新報",
    "tnl the news lens 關鍵評論網": "關鍵評論網",
    "pchome online 新聞": "PChome新聞",
    "pchome online新聞": "PChome新聞",
    "pchome online 股市": "PChome新聞",
    "cmoney投資網誌": "CMoney",
    "中時新聞網": "中時新聞網",
    "中時電子報": "中時新聞網",
    "chinatimes": "中時新聞網",
    "tvbs新聞網": "TVBS",
    "tvbs新聞": "TVBS",
    "tvbs": "TVBS",
    "三立新聞網 setn.com": "三立新聞網",
    "三立新聞": "三立新聞網",
    "setn": "三立新聞網",
    "民視健康長照網": "民視",
    "民視新聞網": "民視",
    "ftv": "民視",
    "公視新聞網 pnn": "公視",
    "公視新聞網": "公視",
    "公視新聞": "公視",
    "pts": "公視",
    "rti 中央廣播電臺": "中央廣播電台",
    "中央廣播電臺": "中央廣播電台",
    "中央廣播電台": "中央廣播電台",
    "風傳媒": "風傳媒",
    "storm": "風傳媒",
    "鏡週刊 mirror media": "鏡週刊",
    "鏡週刊mirror media": "鏡週刊",
    "鏡週刊": "鏡週刊",
    "上報 up media": "上報",
    "上報": "上報",
    "經濟日報": "經濟日報",
    "工商時報": "工商時報",
    "東森新聞": "東森新聞",
    "東森電視": "東森新聞",
    "華視新聞網": "華視",
    "台視新聞網": "台視",
    "newtalk新聞": "新頭殼",
    "新頭殼newtalk": "新頭殼",
    "菱傳媒": "菱傳媒",
    "太報 taisounds": "太報",
    "太報taisounds": "太報",
    "太報": "太報",
    "nownews今日新聞": "NOWnews",
    "nownews": "NOWnews",
    "yahoo奇摩新聞": "Yahoo奇摩新聞",
    "yahoo奇摩（即時新聞）": "Yahoo奇摩新聞",
    "yahoo新聞": "Yahoo奇摩新聞",
    "yahoo": "Yahoo奇摩新聞",
    "bbc中文": "BBC中文",
    "bbc 中文": "BBC中文",
    "bbc news": "BBC中文",
    "bbc.com": "BBC中文",
    "bbc": "BBC中文",
    "sky news": "Sky News",
    "the hill": "The Hill",
    "axios": "Axios",
}

_EN_SOURCE_ALIASES: dict[str, str] = {
    "bbc": "BBC News",
    "bbc news": "BBC News",
    "bbc.com": "BBC News",
    "npr": "NPR",
    "the guardian": "The Guardian",
    "guardian": "The Guardian",
    "al jazeera": "Al Jazeera",
    "al jazeera english": "Al Jazeera",
    "pbs newshour": "PBS NewsHour",
    "pbs": "PBS NewsHour",
    "dw": "DW",
    "deutsche welle": "DW",
    "france 24": "France 24",
    "france24": "France 24",
    "cnbc": "CNBC",
    "cbs news": "CBS News",
    "abc news": "ABC News",
    "cbc news": "CBC News",
    "cbc": "CBC News",
    "politico": "Politico",
    "ap": "AP News",
    "ap news": "AP News",
    "associated press": "AP News",
    "reuters": "Reuters",
    "cnn": "CNN",
    "nbc news": "NBC News",
    "fox news": "Fox News",
    "usa today": "USA Today",
    "sky news": "Sky News",
    "the hill": "The Hill",
    "axios": "Axios",
    "yahoo": "Yahoo News",
    "yahoo news": "Yahoo News",
    "yahoo finance": "Yahoo Finance",
}

# Backward-compatible export (Chinese aliases)
_SOURCE_ALIASES: dict[str, str] = _ZH_SOURCE_ALIASES

_ZH_SOURCE_ALIASES_SORTED: tuple[tuple[str, str], ...] = tuple(
    sorted(_ZH_SOURCE_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)
)
_EN_SOURCE_ALIASES_SORTED: tuple[tuple[str, str], ...] = tuple(
    sorted(_EN_SOURCE_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)
)

_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "yclid",
        "msclkid",
        "oc",
        "from",
        "ref",
        "source",
        "maca",
        "cvid",
        "guccounter",
        "guce_referrer",
        "guce_referrer_sig",
        "cmpid",
        "share",
        "mc_cid",
        "mc_eid",
        "spm",
        "s",
        "si",
        "feature",
    }
)

# Pure entertainment / gaming / sports sub-channels excluded to focus on public affairs & finance
_EXCLUDED_SOURCES: frozenset[str] = frozenset(
    {
        "噓！星聞",
        "娛樂星聞",
        "ETtoday星光雲",
        "ETtoday運動雲",
        "udn遊戲角落",
        "4Gamers",
        "GameApps.hk",
        "games.gg",
        "GNN 新聞網",
        "巴哈姆特",
        "Yahoo運動",
        "自由體育",
        "自由娛樂",
        "Facebook",
        "Instagram",
        "Threads",
        "YouTube",
        "PTT",
        "JUKSY 街星",
        "ELLE",
        "自由評論網",
        "OpenAI",
        "Vogue Taiwan",
        "運動筆記",
        "oneone宇宙",
        "蘋果仁",
        "三嘻行動哇 Yipee!",
        "硬是要學",
        "電腦王阿達",
        "Mobile01",
        "DCFever.com",
        "T客邦",
        "澳門日報",
        "纽约时报中文网",
        "紐約時報中文網",
        "Singtaousa",
        "singtao.ca",
    }
)

_EXCLUDED_URL_HOSTS: frozenset[str] = frozenset(
    {
        "facebook.com",
        "www.facebook.com",
        "m.facebook.com",
        "instagram.com",
        "www.instagram.com",
        "threads.net",
        "www.threads.net",
        "youtube.com",
        "www.youtube.com",
        "talk.ltn.com.tw",
        "ent.ltn.com.tw",
        "sports.ltn.com.tw",
        "opinion.udn.com",
    }
)

_PORTAL_OUTLETS: frozenset[str] = frozenset(
    {
        "Yahoo奇摩新聞",
        "LINE TODAY",
        "PChome新聞",
        "蕃新聞",
        "MSN",
    }
)

_MAINSTREAM_OUTLETS_ZH: frozenset[str] = frozenset(
    {
        "中央社",
        "自由時報",
        "聯合新聞網",
        "中時新聞網",
        "ETtoday",
        "TVBS",
        "三立新聞網",
        "民視",
        "公視",
        "東森新聞",
        "華視",
        "台視",
        "新頭殼",
        "風傳媒",
        "鏡週刊",
        "鏡新聞",
        "上報",
        "太報",
        "經濟日報",
        "工商時報",
        "鉅亨網",
        "NOWnews",
        "中央廣播電台",
        "關鍵評論網",
        "科技新報",
        "報導者",
        "天下雜誌",
        "遠見雜誌",
        "今周刊",
        "BBC中文",
        "德國之聲",
        "法廣RFI",
        "壹蘋新聞網",
        "中天新聞網",
    }
)

_MAINSTREAM_OUTLETS_EN: frozenset[str] = frozenset(
    {
        "BBC News",
        "Reuters",
        "AP News",
        "NPR",
        "Al Jazeera",
        "The Guardian",
        "PBS NewsHour",
        "DW",
        "France 24",
        "CNBC",
        "CBS News",
        "ABC News",
        "NBC News",
        "CBC News",
        "Politico",
        "CNN",
        "Fox News",
        "USA Today",
        "The Hill",
        "Axios",
        "Sky News",
        "The New York Times",
        "The Washington Post",
        "Bloomberg.com",
    }
)


def _outlet_priority_tier(source: str, *, lang: str = "zh") -> int:
    """Return outlet priority tier: 2=mainstream, 1=other named outlet, 0=portal or raw domain."""
    s = (source or "").strip()
    if not s or s in _PORTAL_OUTLETS:
        return 0
    mainstream = _MAINSTREAM_OUTLETS_EN if lang == "en" else _MAINSTREAM_OUTLETS_ZH
    if s in mainstream:
        return 2
    if "." in s and re.search(r"\.[a-z]{2,}", s.lower()):
        return 0
    return 1

_OPINION_TITLE_PATTERN = re.compile(
    r"^(?:自由廣場|自由開講|蘋果論壇|聯合報黑白集|黑白集|社論|短評|名家評論|觀點投書|讀者投書|投書|專欄)\s*[》〉｜|：:/／]"
    r"|(?:專欄|社論|投書)\s*[）)】]$"
    r"|^(?:Opinion|Editorial|Commentary|Op-Ed|Letters? to the Editor)\s*[:|\-—]",
    re.IGNORECASE,
)

# Exclude entertainment, sports, celebrity, lifestyle, and hard-paywall domains for English mode
_EN_EXCLUDED_URL_HOSTS: frozenset[str] = frozenset(
    {
        "espn.com",
        "www.espn.com",
        "tmz.com",
        "www.tmz.com",
        "people.com",
        "www.people.com",
        "variety.com",
        "www.variety.com",
        "hollywoodreporter.com",
        "www.hollywoodreporter.com",
        "eonline.com",
        "www.eonline.com",
        "ew.com",
        "ign.com",
        "www.ign.com",
        "bleacherreport.com",
        "wsj.com",
        "www.wsj.com",
        "ft.com",
        "www.ft.com",
        "barrons.com",
        "www.barrons.com",
        "economist.com",
        "www.economist.com",
    }
)

_EN_EXCLUDED_PATH_PATTERN = re.compile(
    r"/(?:entertainment|sports?|celebrity|lifestyle|culture|movies?|music|tv|gaming|arts|fashion|travel|food|horoscopes?)/",
    re.IGNORECASE,
)

_EN_EXCLUDED_TITLE_PATTERN = re.compile(
    r"\b(?:box office|oscar|oscars|grammy|grammys|emmy|emmys|kardashian|taylor swift|nfl|nba|mlb|nhl|premier league|champions league|world cup|horoscope|celebrity|red carpet)\b",
    re.IGNORECASE,
)

_PROPER_NOUN_LABELS: frozenset[str] = frozenset(
    {"PERSON", "PER", "GPE", "LOC", "ORG", "NORP", "EVENT"}
)

_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:延伸閱讀|相關新聞|更多新聞|訂閱|追蹤|廣告|記者.+報導)"),
    re.compile(r"^(?:Copyright|All rights reserved|©)", re.IGNORECASE),
    re.compile(r"^（圖／.*）$"),
)

_BOILERPLATE_CONTAINS_PATTERN = re.compile(
    r"本網站使用\s*cookie|cookie\s*政策|隱私權政策|同意使用|IWIN網路內容防護|人才招募|"
    r"關於[^\s]{1,10}\s+RSS|"
    r"\b(?:we use cookies|accept all cookies|cookie policy|privacy policy|"
    r"enable javascript|please subscribe|sign in to continue|all rights reserved)\b",
    re.IGNORECASE,
)


@dataclass
class RawNewsItem:
    """A normalized news article fetched from RSS / webpage."""

    title: str
    lead: str
    source: str
    url: str
    published_at: datetime
    entities: list[str] = field(default_factory=list)
    parsed_article: ParsedArticle | None = None


# ── Normalization & Extraction Helpers ────────────────────────────────────────


def normalize_source_name(raw_source: str, *, lang: str = "zh") -> str:
    """Normalize news outlet names to canonical display labels (language-aware)."""
    cleaned = re.sub(r"\s+", " ", (raw_source or "").strip())
    if not cleaned:
        return "未知媒體"
    key = cleaned.lower()
    aliases = _EN_SOURCE_ALIASES if lang == "en" else _ZH_SOURCE_ALIASES
    aliases_sorted = _EN_SOURCE_ALIASES_SORTED if lang == "en" else _ZH_SOURCE_ALIASES_SORTED
    if key in aliases:
        return aliases[key]
    for alias, canonical in aliases_sorted:
        if alias.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", key):
                return canonical
        elif alias in key:
            return canonical
    return cleaned


_CATEGORY_SUFFIX_PATTERN = re.compile(
    r"\s*[|｜\-–—]\s*(?:政治快訊|政治焦點|政治|財經焦點|財經|社會|生活|國際|運動|娛樂|金融|證券|"
    r"即時|焦點|地方|要聞|產經|體育|科技|兩岸|健康|旅遊|汽車|軍武|"
    r"2026九合一選舉|九合一選舉|CTWANT|青年日報|加拿大新闻网|民視新聞網)\s*$",
    re.IGNORECASE,
)


def clean_rss_title(
    raw_title: str,
    default_source: str = "",
    *,
    lang: str = "zh",
) -> tuple[str, str]:
    """Strip Google News trailing ' - OutletName' suffix and multi-layer category tags."""
    title = re.sub(r"\s+", " ", (raw_title or "").strip())
    source = default_source

    # Google News format: "Headline text - 中央社"
    match = re.match(r"^(?P<head>.+?)\s+[-–—|｜]\s+(?P<src>[^-–—|｜]{2,25})$", title)
    if match:
        head_candidate = match.group("head").strip()
        src_candidate = match.group("src").strip()
        if len(head_candidate) >= 6:
            title = head_candidate
            if not source or source.lower() in {"google news", "yahoo奇摩新聞"}:
                source = src_candidate

    # Strip leading bracketed category tags such as "[國際] "
    title = re.sub(r"^\[[^\]]{1,8}\]\s*", "", title)

    # Strip multi-layer trailing section/category markers such as "| 生活 | CTWANT" or "| 2026九合一選舉"
    for _ in range(3):
        stripped = _CATEGORY_SUFFIX_PATTERN.sub("", title).strip()
        if stripped == title:
            break
        title = stripped

    resolved_source = normalize_source_name(source, lang=lang)
    # Strip trailing exact outlet name suffix left behind when default_source was already provided
    if resolved_source:
        title = re.sub(
            rf"\s*[|｜]\s*{re.escape(resolved_source)}\s*$",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()

    return title, resolved_source


def normalize_url(url: str) -> str:
    """Normalize URL for deduplication while preserving content-identifying query params."""
    parsed = urlparse((url or "").strip())
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not (
            k.lower().startswith("utm_")
            or k.lower().startswith("at_")
            or k.lower() in _TRACKING_QUERY_PARAMS
        )
    ]
    kept_params.sort(key=lambda kv: (kv[0].lower(), kv[1]))
    query = urlencode(kept_params)
    return urlunparse((parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), "", query, ""))


def extract_lead_paragraphs(
    html_or_text: str,
    *,
    title: str = "",
    max_paragraphs: int = 2,
) -> str:
    """Extract the first *max_paragraphs* meaningful lead paragraphs from HTML/text."""
    raw = (html_or_text or "").strip()
    if not raw:
        return ""

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")

    # Capture meta descriptions before decomposing tags for Cookie-banner/JS-page fallbacks
    meta_candidates: list[str] = []
    for attrs in ({"property": "og:description"}, {"name": "description"}):
        tag = soup.find("meta", attrs=attrs)
        if tag is not None:
            content = str(tag.get("content") or "").strip()
            if content:
                meta_candidates.append(content)

    for tag in soup(["script", "style", "noscript", "aside", "nav", "footer", "header", "img", "figure", "figcaption", "iframe"]):
        tag.decompose()

    # Prefer <article> or <main> if present
    container = soup.find("article") or soup.find("main") or soup
    p_tags = container.find_all("p")

    # Google News RSS <description> is an <ol><li> link list without <p> prose — skip it
    if not p_tags and container.find(["ol", "ul"]) and not meta_candidates:
        return ""

    if p_tags:
        candidates = [p.get_text(" ", strip=True) for p in p_tags]
    else:
        # Always extract plain text via BeautifulSoup so raw HTML tags never leak
        candidates = container.get_text("\n", strip=True).splitlines()

    def _clean_lead_candidate(cand: str, norm_t: str) -> str | None:
        cand_no_url = re.sub(r"https?://\S+", "", cand)
        cleaned = clean_article_text(cand_no_url)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) < 15:
            return None
        if norm_t and re.sub(r"\s+", "", cleaned) == norm_t:
            return None
        if any(pat.match(cleaned) for pat in _BOILERPLATE_PATTERNS):
            return None
        if _BOILERPLATE_CONTAINS_PATTERN.search(cleaned):
            return None
        return cleaned

    paragraphs: list[str] = []
    norm_title = re.sub(r"\s+", "", title)
    for cand in candidates:
        cleaned = _clean_lead_candidate(cand, norm_title)
        if cleaned and cleaned not in paragraphs:
            paragraphs.append(cleaned)
        if len(paragraphs) >= max_paragraphs:
            break

    if not paragraphs:
        for meta_cand in meta_candidates:
            cleaned_meta = _clean_lead_candidate(meta_cand, norm_title)
            if cleaned_meta:
                return cleaned_meta[:400]

    if not paragraphs:
        fallback = re.sub(r"https?://\S+", "", container.get_text(" ", strip=True))
        fallback = clean_article_text(fallback)
        fallback = re.sub(r"\s+", " ", fallback).strip()
        if (
            len(fallback) >= 15
            and (not norm_title or re.sub(r"\s+", "", fallback) != norm_title)
            and not _BOILERPLATE_CONTAINS_PATTERN.search(fallback)
        ):
            return fallback[:400]
        return ""

    return "\n".join(paragraphs)


def is_within_window(
    published_at: datetime,
    *,
    now: datetime | None = None,
    hours: int = 24,
) -> bool:
    """Return True if *published_at* is within the past *hours* relative to *now*."""
    ref = now or datetime.now(timezone.utc)
    pub_utc = published_at.astimezone(timezone.utc)
    ref_utc = ref.astimezone(timezone.utc)
    return (ref_utc - timedelta(hours=hours)) <= pub_utc <= (ref_utc + timedelta(hours=2))


# ── RSS & Webpage Fetching ────────────────────────────────────────────────────


def _parse_entry_datetime(entry: Any) -> datetime | None:
    parsed_tm = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed_tm is None:
        return None
    ts = calendar.timegm(parsed_tm)
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _is_eligible_news_item(
    title: str,
    source: str,
    link: str,
    *,
    lang: str = "zh",
) -> bool:
    """Return True if an entry represents an eligible news article (not social, opinion, or entertainment)."""
    if not title or not link:
        return False
    if lang == "en":
        if len(re.findall(r"[A-Za-z0-9]+", title)) < 3:
            return False
    else:
        if len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9]", title)) < 7:
            return False
    if _OPINION_TITLE_PATTERN.search(title):
        return False
    parsed_url = urlparse(link)
    host = parsed_url.netloc.lower()
    if host in _EXCLUDED_URL_HOSTS:
        return False
    if lang == "en":
        if host in _EN_EXCLUDED_URL_HOSTS:
            return False
        if _EN_EXCLUDED_PATH_PATTERN.search(parsed_url.path):
            return False
        if _EN_EXCLUDED_TITLE_PATTERN.search(title):
            return False
    if source in {"Google News", "未知媒體"} or source in _EXCLUDED_SOURCES:
        return False
    return True


def _fetch_single_feed_status(
    feed_cfg: dict[str, str],
    *,
    now: datetime,
    hours: int,
    lang: str = "zh",
    timeout: float = 12.0,
    client: Any | None = None,
) -> tuple[list[RawNewsItem], bool, str | None]:
    import feedparser
    import httpx

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    parsed = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            if client is not None:
                resp = client.get(feed_cfg["url"], headers=headers, timeout=timeout, follow_redirects=True)
            else:
                resp = httpx.get(feed_cfg["url"], headers=headers, timeout=timeout, follow_redirects=True)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
            last_exc = None
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    if last_exc is not None or parsed is None:
        logger.warning("Failed to fetch RSS '%s': %s", feed_cfg["name"], last_exc)
        return [], False, str(last_exc)

    items: list[RawNewsItem] = []
    for entry in parsed.entries:
        pub_dt = _parse_entry_datetime(entry)
        if pub_dt is None or not is_within_window(pub_dt, now=now, hours=hours):
            continue

        raw_title = entry.get("title", "")
        cfg_source = feed_cfg.get("default_source", "")
        is_aggregator = cfg_source in {"Google News", "Yahoo奇摩新聞"}

        entry_source = ""
        if is_aggregator:
            if hasattr(entry, "source") and isinstance(entry.source, dict):
                entry_source = entry.source.get("title", "")
            elif hasattr(entry, "source") and hasattr(entry.source, "title"):
                entry_source = str(entry.source.title)

        default_src = entry_source or cfg_source
        title, source = clean_rss_title(raw_title, default_source=default_src, lang=lang)
        # Reject photo-agency / photographer credits accidentally parsed as outlet names
        if any(tok in source for tok in ("©", "POOL", "via ", "Getty", "Shutterstock")):
            source = cfg_source

        link = (entry.get("link") or "").strip()
        if not _is_eligible_news_item(title, source, link, lang=lang):
            continue

        summary_html = entry.get("summary") or entry.get("description") or ""
        if feed_cfg.get("default_source") == "Google News" and "<li" in summary_html.lower():
            # Unpack Google News <ol><li> multi-outlet links into clean plain-text items
            from bs4 import BeautifulSoup

            gn_soup = BeautifulSoup(summary_html, "html.parser")
            unpacked_any = False
            for li in gn_soup.find_all("li"):
                a_tag = li.find("a")
                if not a_tag:
                    continue
                li_title_raw = a_tag.get_text(" ", strip=True)
                li_href = (a_tag.get("href") or "").strip()
                font_tag = li.find("font")
                li_src_raw = font_tag.get_text(" ", strip=True) if font_tag else ""
                li_title, li_src = clean_rss_title(li_title_raw, default_source=li_src_raw, lang=lang)
                if _is_eligible_news_item(li_title, li_src, li_href, lang=lang):
                    items.append(
                        RawNewsItem(
                            title=li_title,
                            lead="",
                            source=li_src,
                            url=li_href,
                            published_at=pub_dt,
                        )
                    )
                    unpacked_any = True
            if unpacked_any:
                continue

        lead = extract_lead_paragraphs(summary_html, title=title, max_paragraphs=2)

        items.append(
            RawNewsItem(
                title=title,
                lead=lead,
                source=source,
                url=link,
                published_at=pub_dt,
            )
        )

    return items, True, None


def _fetch_single_feed(
    feed_cfg: dict[str, str],
    *,
    now: datetime,
    hours: int,
    timeout: float = 12.0,
) -> list[RawNewsItem]:
    items, _, _ = _fetch_single_feed_status(feed_cfg, now=now, hours=hours, timeout=timeout)
    return items


def _enrich_short_leads(items: list[RawNewsItem], *, max_workers: int = 10) -> None:
    """Fetch full HTML lead paragraphs for items whose RSS summary is too short."""
    import httpx

    targets = [
        item
        for item in items
        if len(item.lead) < 60
        and "news.google.com/rss/articles" not in item.url
        and item.lead != ""  # skip unpacked Google News title-only entries
    ][:60]
    if not targets:
        return

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    with httpx.Client(
        headers=headers,
        timeout=4.0,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=max_workers),
    ) as client:
        def _fetch_lead(item: RawNewsItem) -> bool:
            try:
                resp = client.get(item.url)
                if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
                    extracted = extract_lead_paragraphs(resp.text, title=item.title, max_paragraphs=2)
                    if len(extracted) > len(item.lead):
                        item.lead = extracted
                        return True
            except Exception as exc:  # noqa: BLE001
                logger.debug("Lead enrichment skipped for %s: %s", item.url, exc)
            return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_fetch_lead, targets))
        logger.debug("Short-lead enrichment updated %d/%d items.", sum(results), len(targets))


def enrich_cluster_leads(
    clusters: list[list[RawNewsItem]],
    *,
    max_workers: int = 8,
    max_leads_per_cluster: int = 5,
    max_gnews_decodes: int = 60,
) -> None:
    """Decode Google News URLs and fetch lead paragraphs ONLY for surviving clustered events.

    Caps per-cluster lead enrichment and total ``gnewsdecoder`` calls so expanded
    events stay fast on CPU-only GitHub Actions runners.
    """
    import httpx

    targets: list[RawNewsItem] = []
    gnews_target_urls: set[int] = set()
    gnews_count = 0

    for cl in clusters:
        have_lead = sum(1 for it in cl if len(it.lead) >= 60)
        if have_lead >= max_leads_per_cluster:
            continue
        need = max_leads_per_cluster - have_lead
        for it in cl:
            if len(it.lead) >= 60:
                continue
            is_gnews = "news.google.com/rss/articles" in it.url
            if is_gnews:
                if gnews_count >= max_gnews_decodes:
                    continue
                gnews_count += 1
                gnews_target_urls.add(id(it))
            targets.append(it)
            need -= 1
            if need <= 0:
                break

    if not targets:
        return

    try:
        from googlenewsdecoder import gnewsdecoder
    except ImportError:
        gnewsdecoder = None

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    gnews_sem = threading.Semaphore(5)

    with httpx.Client(
        headers=headers,
        timeout=5.0,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=max_workers),
    ) as client:
        def _enrich_one(item: RawNewsItem) -> bool:
            url = item.url
            if id(item) in gnews_target_urls and "news.google.com/rss/articles" in url and gnewsdecoder is not None:
                try:
                    with gnews_sem:
                        res = gnewsdecoder(url, interval=0.05)
                    decoded = (res or {}).get("decoded_url")
                    if decoded:
                        url = decoded
                        item.url = decoded
                except Exception as exc:  # noqa: BLE001
                    logger.debug("gnewsdecoder failed for %s: %s", url, exc)
                    return False
            if "news.google.com/rss/articles" in url:
                return False
            try:
                resp = client.get(url)
                if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
                    extracted = extract_lead_paragraphs(resp.text, title=item.title, max_paragraphs=2)
                    if len(extracted) > len(item.lead):
                        item.lead = extracted
                        item.parsed_article = None  # invalidate title-only parse so lead is batch re-parsed
                        return True
            except Exception as exc:  # noqa: BLE001
                logger.debug("Cluster lead fetch failed for %s: %s", url, exc)
            return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_enrich_one, targets))
        logger.info(
            "Cluster lead enrichment updated %d/%d items (%d gnews decodes attempted).",
            sum(results),
            len(targets),
            gnews_count,
        )


def fetch_taiwan_news(
    feeds: Sequence[dict[str, str]] | None = None,
    *,
    hours: int = 12,
    max_articles: int = 1200,
    max_per_source: int = 120,
    fetch_pages: bool = True,
    now: datetime | None = None,
    stats_out: dict[str, Any] | None = None,
    lang: str = "zh",
) -> list[RawNewsItem]:
    """Fetch, filter (past *hours*), deduplicate, and enrich news items."""
    ref_now = now or datetime.now(timezone.utc)
    default_feeds = ENGLISH_RSS_FEEDS if lang == "en" else TAIWAN_RSS_FEEDS
    feed_list = list(feeds or default_feeds)
    google_feeds = [f for f in feed_list if "news.google.com" in f["url"]]
    other_feeds = [f for f in feed_list if "news.google.com" not in f["url"]]
    raw_items: list[RawNewsItem] = []
    succeeded = 0
    failed_feeds: list[str] = []

    import httpx

    with httpx.Client(limits=httpx.Limits(max_connections=12)) as rss_client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            future_map = {
                pool.submit(
                    _fetch_single_feed_status,
                    cfg,
                    now=ref_now,
                    hours=hours,
                    lang=lang,
                    client=rss_client,
                ): cfg
                for cfg in other_feeds
            }
            for fut in concurrent.futures.as_completed(future_map):
                cfg = future_map[fut]
                try:
                    items, ok, _ = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Unexpected error fetching RSS '%s': %s", cfg["name"], exc)
                    items, ok = [], False
                if ok:
                    succeeded += 1
                    raw_items.extend(items)
                else:
                    failed_feeds.append(cfg["name"])

        # Fetch Google News feeds sequentially with brief spacing to avoid 429 rate limits
        for idx, cfg in enumerate(google_feeds):
            if idx > 0:
                time.sleep(0.5)
            items, ok, _ = _fetch_single_feed_status(
                cfg,
                now=ref_now,
                hours=hours,
                lang=lang,
                client=rss_client,
            )
            if ok:
                succeeded += 1
                raw_items.extend(items)
            else:
                failed_feeds.append(cfg["name"])

    # Pass 1: Deduplicate preferring direct URLs and richer leads over Google News proxy entries
    seen_urls: set[str] = set()
    seen_titles: set[tuple[str, str]] = set()
    deduped_all: list[RawNewsItem] = []

    raw_items.sort(
        key=lambda x: (
            "news.google.com/rss/articles" not in x.url,
            len(x.lead) > 0,
            len(x.lead),
            x.published_at,
        ),
        reverse=True,
    )
    for item in raw_items:
        norm_u = normalize_url(item.url)
        norm_t = re.sub(r"\s+", "", item.title)
        if norm_u in seen_urls or (item.source, norm_t) in seen_titles:
            continue
        seen_urls.add(norm_u)
        seen_titles.add((item.source, norm_t))
        deduped_all.append(item)

    # Pass 2: Sort by recency, then balance per source and apply overall cap
    deduped_all.sort(key=lambda x: x.published_at, reverse=True)
    source_counts: Counter[str] = Counter()
    deduped: list[RawNewsItem] = []
    for item in deduped_all:
        if source_counts[item.source] >= max_per_source:
            continue
        source_counts[item.source] += 1
        deduped.append(item)

    capped = deduped[:max_articles]
    if fetch_pages and capped:
        _enrich_short_leads(capped)

    if stats_out is not None:
        stats_out.update(
            {
                "feeds_total": len(feed_list),
                "feeds_succeeded": succeeded,
                "feeds_failed": len(failed_feeds),
                "failed_feeds": sorted(failed_feeds),
                "raw_items_count": len(raw_items),
                "deduped_items_count": len(capped),
            }
        )

    logger.info(
        "Feed health: %d/%d succeeded (%d failed); fetched %d unique articles within past %dh.",
        succeeded,
        len(feed_list),
        len(failed_feeds),
        len(capped),
        hours,
    )
    return capped


# ── Event Clustering (MiniLM-L12-v2 + Proper Noun Overlap) ────────────────────


def _extract_entities_and_cache_parses(
    items: list[RawNewsItem],
    *,
    lang: str = "zh",
) -> None:
    """Use spaCy pipeline once to extract proper nouns and cache ParsedArticles."""
    from news_deframe.parser.entities import extract_entity_modifiers
    from news_deframe.parser.spacy_loader import get_nlp_for_lang
    from news_deframe.parser.svo import extract_svo

    nlp = get_nlp_for_lang("en" if lang == "en" else "zh")
    texts = [
        clean_article_text(f"{item.title}\n{item.lead}".strip())
        for item in items
    ]
    for item, doc in zip(items, nlp.pipe(texts, batch_size=16)):
        raw_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        sentences: list[str] = []
        for s in raw_sentences:
            if sentences and re.search(r"\d+\.$", sentences[-1]) and re.match(r"^\d+", s):
                sentences[-1] = sentences[-1] + s
            else:
                sentences.append(s)

        svo_records = extract_svo(doc, lang=lang)
        entity_modifiers = extract_entity_modifiers(doc)

        # Collect proper nouns for clustering overlap
        ents: list[str] = []
        for ent in doc.ents:
            if ent.label_ in _PROPER_NOUN_LABELS:
                surface = ent.text.strip()
                if len(surface) >= 2 and surface not in ents:
                    ents.append(surface)
        for em in entity_modifiers:
            if em.entity_type in _PROPER_NOUN_LABELS and len(em.entity_name) >= 2:
                if em.entity_name not in ents:
                    ents.append(em.entity_name)

        item.entities = ents
        item.parsed_article = ParsedArticle(
            article_id=item.source,
            svo_records=svo_records,
            entity_modifiers=entity_modifiers,
            sentences=sentences,
        )


def _build_combined_feature_matrix(
    items: Sequence[RawNewsItem],
    embeddings: np.ndarray,
    entity_weight: float = 0.25,
) -> np.ndarray:
    """Combine L2-normalized dense embeddings with IDF-weighted proper-noun vectors."""
    n = len(items)
    if entity_weight <= 0.0 or n == 0:
        return embeddings

    df_counts: Counter[str] = Counter()
    for item in items:
        for ent in set(item.entities):
            df_counts[ent] += 1

    vocab = sorted(ent for ent, cnt in df_counts.items() if cnt >= 2)
    if not vocab:
        return embeddings

    vocab_idx = {ent: idx for idx, ent in enumerate(vocab)}
    ent_mat = np.zeros((n, len(vocab)), dtype=np.float32)

    for i, item in enumerate(items):
        for ent in set(item.entities):
            j = vocab_idx.get(ent)
            if j is not None:
                idf = math.log((1.0 + n) / (1.0 + df_counts[ent])) + 1.0
                ent_mat[i, j] = float(idf)

    # L2-normalize each row
    norms = np.linalg.norm(ent_mat, axis=1, keepdims=True)
    has_ent = (norms[:, 0] > 0)
    ent_mat[has_ent] = ent_mat[has_ent] / norms[has_ent]

    # Blend so cosine_sim(v_i, v_j) = (1 - w)*cos(emb) + w*cos(ent) when both have entities
    w_emb = math.sqrt(max(0.0, 1.0 - entity_weight))
    w_ent = math.sqrt(min(1.0, entity_weight))

    scaled_emb = embeddings.copy()
    scaled_emb[has_ent] *= w_emb
    scaled_ent = ent_mat * w_ent

    return np.hstack([scaled_emb, scaled_ent]).astype(np.float32)


_GENERIC_CLUSTER_ENTITIES: frozenset[str] = frozenset(
    {
        "台灣", "臺灣", "中華民國", "美國", "中國", "大陸", "日本", "韓國",
        "政府", "行政院", "立法院", "國民黨", "民進黨", "民眾黨", "藍營", "綠營", "白營",
        "總統", "院長", "部長", "市長", "縣長", "議員", "立委", "議長", "副議長",
        "主席", "黨部", "黨籍", "黨紀", "選舉", "警方", "台灣人",
    }
)


def _split_incoherent_cluster(
    cluster_indices: list[int],
    cand_items: Sequence[RawNewsItem],
    sim_emb: np.ndarray,
    *,
    min_emb_edge: float = 0.78,
    min_bigram_edge: float = 0.15,
    min_ent_emb_edge: float = 0.60,
    min_bigram_emb_edge: float = 0.55,
    entity_df: Counter[str] | None = None,
) -> list[list[RawNewsItem]]:
    """Split a cluster into topically cohesive connected components.

    Ignores generic party/office/country entities and requires semantic support
    so broad terms (e.g. '國民黨' / '議長') never bridge unrelated local stories.
    """
    m = len(cluster_indices)
    if m <= 1:
        return [[cand_items[i] for i in cluster_indices]]

    total_cands = len(cand_items)
    max_entity_df = max(3, int(0.03 * total_cands))
    if entity_df is not None:
        ent_sets = [
            {
                e for e in cand_items[i].entities
                if entity_df.get(e, 0) < max_entity_df and e not in _GENERIC_CLUSTER_ENTITIES
            }
            for i in cluster_indices
        ]
    else:
        ent_sets = [
            {e for e in cand_items[i].entities if e not in _GENERIC_CLUSTER_ENTITIES}
            for i in cluster_indices
        ]
    bg_sets = [_event_bigrams(cand_items[i].title) for i in cluster_indices]

    adj: list[list[int]] = [[] for _ in range(m)]
    for a in range(m):
        idx_a = cluster_indices[a]
        for b in range(a + 1, m):
            idx_b = cluster_indices[b]
            shared_ent = bool(ent_sets[a] & ent_sets[b])
            jacc = (
                len(bg_sets[a] & bg_sets[b]) / len(bg_sets[a] | bg_sets[b])
                if (bg_sets[a] and bg_sets[b])
                else 0.0
            )
            emb_sim = float(sim_emb[idx_a, idx_b])
            if (
                (shared_ent and emb_sim >= min_ent_emb_edge)
                or (jacc >= min_bigram_edge and emb_sim >= min_bigram_emb_edge)
                or emb_sim >= min_emb_edge
            ):
                adj[a].append(b)
                adj[b].append(a)

    visited = [False] * m
    components: list[list[RawNewsItem]] = []
    for start in range(m):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[RawNewsItem] = []
        while stack:
            cur = stack.pop()
            comp.append(cand_items[cluster_indices[cur]])
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        components.append(comp)
    return components


def _filter_syndicated_portal_reprints(
    cluster_items: list[RawNewsItem],
    *,
    min_sources: int = 3,
    min_original_outlets: int = 2,
) -> list[RawNewsItem]:
    """Strip near-verbatim portal syndications and prevent portal reprints from faking min_sources."""
    non_portals = [it for it in cluster_items if it.source not in _PORTAL_OUTLETS]
    if len(non_portals) < min_original_outlets:
        return []

    non_portal_bgs = [_event_bigrams(it.title) for it in non_portals]
    non_portal_norm_titles = [re.sub(r"[\s\W_]+", "", it.title.lower()) for it in non_portals]

    kept_portals: list[RawNewsItem] = []
    for it in cluster_items:
        if it.source not in _PORTAL_OUTLETS:
            continue
        p_bg = _event_bigrams(it.title)
        p_norm = re.sub(r"[\s\W_]+", "", it.title.lower())
        is_reprint = False
        for np_bg, np_norm in zip(non_portal_bgs, non_portal_norm_titles):
            if p_norm and np_norm and (p_norm in np_norm or np_norm in p_norm):
                is_reprint = True
                break
            if p_bg and np_bg and (len(p_bg & np_bg) / len(p_bg | np_bg)) >= 0.65:
                is_reprint = True
                break
        if not is_reprint:
            kept_portals.append(it)

    merged = sorted(non_portals + kept_portals, key=lambda x: x.published_at, reverse=True)
    return merged if len(merged) >= min_sources else []


def _is_coherent_analyzed_event(event_dict: dict[str, Any]) -> bool:
    """Reject events where 0 shared claims coincide with disconnected article topics."""
    metrics = event_dict.get("metrics") or {}
    if int(metrics.get("shared_claim_count", 0)) >= 1:
        return True

    articles = event_dict.get("articles") or []
    n = len(articles)
    if n < 2:
        return False

    bgs_t = [_event_bigrams(str(a.get("title", ""))) for a in articles]
    bgs_l = [
        _event_bigrams(f"{a.get('title', '')}{str(a.get('lead', ''))[:120]}")
        for a in articles
    ]

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if len(bgs_t[i] & bgs_t[j]) >= 1 or len(bgs_l[i] & bgs_l[j]) >= 3:
                adj[i].append(j)
                adj[j].append(i)

    visited = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return len(visited) == n


def cluster_news_events(
    items: list[RawNewsItem],
    *,
    distance_threshold: float = 0.32,
    min_sources: int = 3,
    entity_weight: float = 0.25,
    max_events: int = 30,
    lang: str = "zh",
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    entity_extractor: Callable[[list[RawNewsItem]], None] | None = None,
) -> list[list[RawNewsItem]]:
    """Cluster articles into hot events with >= *min_sources* distinct outlets."""
    if len(items) < min_sources:
        return []

    from sklearn.cluster import AgglomerativeClustering

    # Title-only embeddings keep direct RSS items (with leads) and Google News items (empty leads)
    # in the exact same semantic space; spaCy NER/SVO still parses title + lead below.
    texts = [item.title.strip() for item in items]

    if embed_fn is None:
        from news_deframe.diff.aligner import embed_sentences

        embeddings = embed_sentences(texts)
    else:
        embeddings = embed_fn(texts)

    # Lossless pre-filter: skip running heavy zh_core_web_trf on isolated single-outlet articles
    # that cannot possibly reach >= min_sources under (1-w)*sim_emb + w*1.0 >= 1 - distance_threshold.
    sim_emb = embeddings @ embeddings.T
    min_emb_sim = max(
        0.45,
        ((1.0 - distance_threshold) - entity_weight) / max(1e-6, 1.0 - entity_weight) - 0.05,
    )
    cand_indices: list[int] = []
    for i, it_i in enumerate(items):
        distinct_neighbors = {
            items[j].source
            for j in range(len(items))
            if j != i and items[j].source != it_i.source and float(sim_emb[i, j]) >= min_emb_sim
        }
        if len(distinct_neighbors) >= max(1, min_sources - 1):
            cand_indices.append(i)

    logger.info(
        "Candidate pre-filter kept %d / %d articles for spaCy NER/SVO parsing (min_emb_sim=%.2f).",
        len(cand_indices),
        len(items),
        min_emb_sim,
    )
    if len(cand_indices) < min_sources:
        return []

    cand_items = [items[i] for i in cand_indices]
    cand_embeddings = embeddings[cand_indices]
    cand_sim_emb = sim_emb[np.ix_(cand_indices, cand_indices)]

    if entity_extractor is not None:
        entity_extractor(cand_items)
    else:
        _extract_entities_and_cache_parses(cand_items, lang=lang)

    entity_df: Counter[str] = Counter()
    for it in cand_items:
        for ent in set(it.entities):
            entity_df[ent] += 1

    features = _build_combined_feature_matrix(cand_items, cand_embeddings, entity_weight=entity_weight)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(features)

    groups: dict[int, list[int]] = {}
    for pos, lbl in enumerate(labels):
        groups.setdefault(int(lbl), []).append(pos)

    surviving: list[list[RawNewsItem]] = []
    for raw_indices in groups.values():
        for cluster_items in _split_incoherent_cluster(
            raw_indices,
            cand_items,
            cand_sim_emb,
            entity_df=entity_df,
        ):
            distinct_sources = {it.source for it in cluster_items}
            if len(distinct_sources) < min_sources:
                continue

            # Deduplicate per outlet: keep longest lead, tie-break latest published_at
            best_by_source: dict[str, RawNewsItem] = {}
            for it in cluster_items:
                prev = best_by_source.get(it.source)
                if prev is None or (len(it.lead), it.published_at) > (len(prev.lead), prev.published_at):
                    best_by_source[it.source] = it

            deduped_cluster = sorted(
                best_by_source.values(),
                key=lambda x: x.published_at,
                reverse=True,
            )
            filtered_cluster = _filter_syndicated_portal_reprints(
                deduped_cluster,
                min_sources=min_sources,
            )
            if filtered_cluster:
                surviving.append(filtered_cluster)

    surviving.sort(
        key=lambda cl: (len(cl), max(x.published_at for x in cl)),
        reverse=True,
    )
    return surviving[:max_events]


_GENERIC_QUERY_TERMS_ZH: frozenset[str] = frozenset(
    {
        "台灣", "臺灣", "美國", "中國", "大陸", "日本", "政府",
        "新聞", "報導", "快訊", "今日", "今天", "表示", "指出",
        "最新", "曝光", "回應", "宣布", "出現", "引發", "持續",
        "議員", "立委", "總統", "院長", "部長", "市長", "縣長",
        "主席", "黨員", "記者", "網友", "警方", "民眾", "資深",
    }
)

_GENERIC_QUERY_TERMS_EN: frozenset[str] = frozenset(
    {
        "taiwan", "us", "usa", "china", "world", "news", "report",
        "reports", "today", "says", "said", "amid", "after", "over",
        "new", "breaking", "live", "update", "updates",
    }
)


def _build_cluster_search_query(
    cluster_items: Sequence[RawNewsItem],
    *,
    lang: str = "zh",
    hours: int = 12,
    max_terms: int = 3,
) -> str:
    """Build a concise Google News RSS search query from a cluster's entities and titles."""
    if not cluster_items:
        return ""

    generic = _GENERIC_QUERY_TERMS_EN if lang == "en" else _GENERIC_QUERY_TERMS_ZH
    titles = [it.title or "" for it in cluster_items]
    titles_lower = [t.lower() for t in titles]

    def _is_generic(t: str) -> bool:
        return t.lower() in generic

    def _title_hit_count(term: str, pool: Sequence[str]) -> int:
        tl = term.lower()
        return sum(1 for t in pool if tl in t)

    def _extract_candidates(pool: Sequence[str], *, include_entities: bool) -> dict[str, list[int]]:
        term_stats: dict[str, list[int]] = {}  # term -> [article_freq, is_entity]
        if include_entities:
            ent_counts: Counter[str] = Counter()
            for it in cluster_items:
                seen_in_art: set[str] = set()
                for ent in it.entities:
                    e = re.sub(r"\s+", " ", (ent or "").strip())
                    if not e:
                        continue
                    if lang == "en":
                        if len(e) < 2 or len(e) > 30:
                            continue
                        key = e.lower()
                    else:
                        if len(e) < 2 or len(e) > 8:
                            continue
                        key = e
                    if key not in seen_in_art:
                        seen_in_art.add(key)
                        ent_counts[e] += 1

            for ent, cnt in ent_counts.items():
                if cnt < 2 and len(cluster_items) >= 3:
                    continue
                term_stats[ent] = [cnt, 1]

        title_term_counts: Counter[str] = Counter()
        for title in pool:
            seen_in_title: set[str] = set()
            if lang == "en":
                for word in re.findall(r"[A-Za-z0-9]{3,}", title):
                    low = word.lower()
                    if low in _EN_STOPWORDS:
                        continue
                    if low not in seen_in_title:
                        seen_in_title.add(low)
                        title_term_counts[word] += 1
            else:
                for chunk in re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]+|[A-Za-z0-9]{2,}", title):
                    if chunk.isascii():
                        if chunk not in seen_in_title:
                            seen_in_title.add(chunk)
                            title_term_counts[chunk] += 1
                    else:
                        clen = len(chunk)
                        for size in range(2, min(6, clen) + 1):
                            for start in range(clen - size + 1):
                                sub = chunk[start : start + size]
                                if sub not in seen_in_title:
                                    seen_in_title.add(sub)
                                    title_term_counts[sub] += 1

        # Prune CJK substrings strictly contained in a longer term with equal/higher frequency
        # (prevents emitting fragments like '嘉義' / '義縣' instead of '嘉義縣').
        pruned_title_terms: dict[str, int] = {}
        if lang == "en":
            pruned_title_terms = {t: c for t, c in title_term_counts.items() if c >= 2}
        else:
            freq_items = [(t, c) for t, c in title_term_counts.items() if c >= 2]
            for t, c in freq_items:
                if t.isascii():
                    pruned_title_terms[t] = c
                    continue
                if any(
                    len(sup) > len(t) and t in sup and sc >= c
                    for sup, sc in freq_items
                ):
                    continue
                pruned_title_terms[t] = c

        for term, cnt in pruned_title_terms.items():
            existing = term_stats.get(term)
            if existing is not None:
                existing[0] = max(existing[0], cnt)
            else:
                if lang == "en" and any(k.lower() == term.lower() for k in term_stats):
                    continue
                term_stats[term] = [cnt, 0]
        return term_stats

    def _pick_best(
        term_stats: dict[str, list[int]],
        pool_lower: Sequence[str],
        *,
        allow_generic: bool,
        selected: Sequence[str],
    ) -> str | None:
        cands = []
        for term, (cnt, is_ent) in term_stats.items():
            if not allow_generic and _is_generic(term):
                continue
            if allow_generic and not _is_generic(term):
                continue
            tl = term.lower()
            if any(tl in s.lower() or s.lower() in tl for s in selected):
                continue
            compact_bonus = 1 if (lang == "en" or 2 <= len(term) <= 4) else 0
            hits = _title_hit_count(term, pool_lower)
            score = (
                hits,
                cnt,
                is_ent,
                compact_bonus,
                -len(term) if (lang != "en" and not is_ent and len(term) > 4) else len(term),
                term,
            )
            cands.append((score, term))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1]

    # Iteratively pick the best term, masking it out of titles so boundary bigrams
    # (e.g. '員黃' spanning '議員' + '黃榮利') can never be selected next.
    # For non-generic ZH residual n-grams, also break chunks on generic terms so
    # compounds like '資深議員' or '宣布退' do not crowd out '嘉義縣' / '退黨'.
    selected: list[str] = []
    masked_titles = list(titles)
    masked_lower = list(titles_lower)
    zh_generic_pat = (
        re.compile("|".join(sorted((re.escape(g) for g in _GENERIC_QUERY_TERMS_ZH), key=len, reverse=True)))
        if lang != "en"
        else None
    )

    for allow_generic in (False, True):
        if allow_generic and len(selected) >= 2:
            break
        while len(selected) < max_terms:
            pool_for_extract = (
                [zh_generic_pat.sub(" ", t) for t in masked_titles]
                if (not allow_generic and zh_generic_pat is not None)
                else masked_titles
            )
            stats = _extract_candidates(pool_for_extract, include_entities=True)
            best = _pick_best(stats, masked_lower, allow_generic=allow_generic, selected=selected)
            if best is None:
                break
            selected.append(best)
            pat = re.compile(re.escape(best), re.IGNORECASE)
            masked_titles = [pat.sub(" ", t) for t in masked_titles]
            masked_lower = [t.lower() for t in masked_titles]

    if len(selected) < 2:
        return ""

    days = max(1, math.ceil(hours / 24))
    return f"{' '.join(selected)} when:{days}d"


def _fetch_google_news_search_items(
    query: str,
    *,
    lang: str = "zh",
    now: datetime,
    hours: int = 12,
    timeout: float = 10.0,
    client: Any | None = None,
) -> list[RawNewsItem]:
    """Query Google News RSS search for a cluster query and return eligible items."""
    import feedparser
    import httpx

    locale = "hl=en-US&gl=US&ceid=US:en" if lang == "en" else "hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    url = f"https://news.google.com/rss/search?q={quote(query)}&{locale}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    try:
        if client is not None:
            resp = client.get(url, headers=headers, timeout=timeout, follow_redirects=True)
        else:
            resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Google News search failed for '%s': %s", query, exc)
        return []

    window_hours = max(hours, 24)
    results: list[RawNewsItem] = []
    for entry in parsed.entries:
        pub_dt = _parse_entry_datetime(entry)
        if pub_dt is None or not is_within_window(pub_dt, now=now, hours=window_hours):
            continue

        entry_source = ""
        if hasattr(entry, "source") and isinstance(entry.source, dict):
            entry_source = entry.source.get("title", "")
        elif hasattr(entry, "source") and hasattr(entry.source, "title"):
            entry_source = str(entry.source.title)

        raw_title = entry.get("title", "")
        title, source = clean_rss_title(
            raw_title,
            default_source=entry_source or "Google News",
            lang=lang,
        )
        if any(tok in source for tok in ("©", "POOL", "via ", "Getty", "Shutterstock")):
            continue

        link = (entry.get("link") or "").strip()
        if not _is_eligible_news_item(title, source, link, lang=lang):
            continue

        results.append(
            RawNewsItem(
                title=title,
                lead="",
                source=source,
                url=link,
                published_at=pub_dt,
            )
        )
    return results


def expand_clusters_via_google_news(
    clusters: list[list[RawNewsItem]],
    *,
    now: datetime | None = None,
    hours: int = 12,
    lang: str = "zh",
    max_outlets_per_event: int = 12,
    request_delay: float = 0.35,
    min_title_sim: float = 0.60,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    fetch_search_fn: Callable[[str, str], list[RawNewsItem]] | None = None,
) -> list[list[RawNewsItem]]:
    """Expand surviving hot event clusters with additional outlets via Google News RSS search."""
    if not clusters:
        return clusters

    ref_now = now or datetime.now(timezone.utc)
    queries: dict[int, str] = {}
    candidates_by_cluster: dict[int, list[RawNewsItem]] = {}

    def _run_fetches(client: Any | None) -> None:
        first_req = True
        for idx, cl in enumerate(clusters):
            non_portal_sources = {it.source for it in cl if it.source not in _PORTAL_OUTLETS}
            if len(non_portal_sources) >= max_outlets_per_event:
                continue
            query = _build_cluster_search_query(cl, lang=lang, hours=hours)
            if not query:
                continue
            queries[idx] = query
            if fetch_search_fn is not None:
                cands = fetch_search_fn(query, lang)
            else:
                if not first_req and request_delay > 0:
                    time.sleep(request_delay)
                first_req = False
                cands = _fetch_google_news_search_items(
                    query,
                    lang=lang,
                    now=ref_now,
                    hours=hours,
                    client=client,
                )
            if cands:
                # Filter out sources / URLs already present in this cluster before embedding
                existing_sources = {it.source for it in cl}
                existing_urls = {normalize_url(it.url) for it in cl if it.url}
                filtered = [
                    c for c in cands
                    if c.source not in existing_sources
                    and normalize_url(c.url) not in existing_urls
                ]
                if filtered:
                    candidates_by_cluster[idx] = filtered

    if fetch_search_fn is not None:
        _run_fetches(None)
    else:
        import httpx

        with httpx.Client(limits=httpx.Limits(max_connections=4)) as client:
            _run_fetches(client)

    if not candidates_by_cluster:
        return clusters

    # Single batched title-only embedding call for speed and title-to-title symmetry
    all_texts: list[str] = []
    cluster_title_slices: dict[int, slice] = {}
    cand_title_slices: dict[int, slice] = {}

    for idx in sorted(candidates_by_cluster):
        cl = clusters[idx]
        start = len(all_texts)
        all_texts.extend(it.title.strip() for it in cl)
        cluster_title_slices[idx] = slice(start, len(all_texts))

        cands = candidates_by_cluster[idx]
        c_start = len(all_texts)
        all_texts.extend(c.title.strip() for c in cands)
        cand_title_slices[idx] = slice(c_start, len(all_texts))

    if embed_fn is None:
        from news_deframe.diff.aligner import embed_sentences

        all_embs = embed_sentences(all_texts)
    else:
        all_embs = embed_fn(all_texts)

    updated: list[list[RawNewsItem]] = []
    total_added = 0

    for idx, cl in enumerate(clusters):
        cands = candidates_by_cluster.get(idx)
        if not cands:
            updated.append(cl)
            continue

        cl_embs = all_embs[cluster_title_slices[idx]]
        cand_embs = all_embs[cand_title_slices[idx]]
        sim_mat = cand_embs @ cl_embs.T  # (n_cand, n_cl)

        cluster_entities = {
            e.strip()
            for it in cl
            for e in it.entities
            if len(e.strip()) >= 2
        }
        cl_bgs = [_event_bigrams(it.title) for it in cl]

        accepted: list[tuple[tuple[bool, float, datetime], RawNewsItem]] = []
        for c_i, cand in enumerate(cands):
            sims = [float(x) for x in sim_mat[c_i]]
            if not sims:
                continue
            max_sim = max(sims)
            mean_sim = sum(sims) / len(sims)
            if max_sim < min_title_sim or mean_sim < (min_title_sim - 0.08):
                continue

            # Lexical / entity coherence guard matching _split_incoherent_cluster
            cand_lower = cand.title.lower()
            shares_ent = any(ent.lower() in cand_lower for ent in cluster_entities)
            cand_bg = _event_bigrams(cand.title)
            max_jacc = (
                max(
                    (len(cand_bg & bg) / len(cand_bg | bg) for bg in cl_bgs if bg),
                    default=0.0,
                )
                if cand_bg
                else 0.0
            )
            if not (shares_ent or max_jacc >= 0.12 or max_sim >= 0.78):
                continue

            rank_key = (
                _outlet_priority_tier(cand.source, lang=lang),
                max_sim,
                cand.published_at,
            )
            accepted.append((rank_key, cand))

        if not accepted:
            updated.append(cl)
            continue

        accepted.sort(key=lambda pair: pair[0], reverse=True)
        best_new_by_source: dict[str, RawNewsItem] = {}
        for _, cand in accepted:
            if cand.source not in best_new_by_source:
                best_new_by_source[cand.source] = cand

        existing_non_portals = [it for it in cl if it.source not in _PORTAL_OUTLETS]
        existing_portals = [it for it in cl if it.source in _PORTAL_OUTLETS]
        new_non_portals = [it for it in best_new_by_source.values() if it.source not in _PORTAL_OUTLETS]
        new_portals = [it for it in best_new_by_source.values() if it.source in _PORTAL_OUTLETS]

        combined = existing_non_portals + new_non_portals + existing_portals + new_portals
        filtered = _filter_syndicated_portal_reprints(combined, min_sources=1, min_original_outlets=1)
        if not filtered:
            updated.append(cl)
            continue

        # Preserve all existing non-portals first, then top new non-portals, then non-reprint portals
        existing_src_set = {it.source for it in existing_non_portals}
        kept_existing_np = [it for it in filtered if it.source in existing_src_set]
        kept_new_np = [
            it for it in new_non_portals
            if any(f.source == it.source for f in filtered)
        ]
        kept_portals = [it for it in filtered if it.source in _PORTAL_OUTLETS]

        capped = (kept_existing_np + kept_new_np + kept_portals)[:max_outlets_per_event]
        added_here = max(0, len(capped) - len(cl))
        total_added += added_here
        if added_here > 0:
            logger.info(
                "Expanded cluster #%d ('%s') from %d -> %d outlets.",
                idx + 1,
                queries.get(idx, ""),
                len(cl),
                len(capped),
            )
        capped.sort(key=lambda x: x.published_at, reverse=True)
        updated.append(capped)

    logger.info("Google News expansion added %d outlet article(s) across %d cluster(s).", total_added, len(updated))
    updated.sort(
        key=lambda cl: (len(cl), max(x.published_at for x in cl)),
        reverse=True,
    )
    return updated


def _dedupe_cluster_after_enrichment(
    cluster_items: list[RawNewsItem],
    *,
    min_sources: int = 3,
) -> list[RawNewsItem]:
    """Collapse items whose decoded normalized URLs collide after gnewsdecoder."""
    ranked = sorted(
        cluster_items,
        key=lambda it: (
            "news.google.com/rss/articles" not in it.url,
            len(it.lead),
            it.published_at,
        ),
        reverse=True,
    )
    seen_urls: set[str] = set()
    seen_sources: set[str] = set()
    kept: list[RawNewsItem] = []
    for it in ranked:
        nu = normalize_url(it.url) if it.url else ""
        if nu and nu in seen_urls:
            continue
        if it.source in seen_sources:
            continue
        if nu:
            seen_urls.add(nu)
        seen_sources.add(it.source)
        kept.append(it)
    kept.sort(key=lambda x: x.published_at, reverse=True)
    return kept if len(kept) >= min_sources else []


# ── Output & Archival Writer ──────────────────────────────────────────────────


def _scan_available_dates(archive_dir: Path, current_date: str) -> list[str]:
    dates: set[str] = {current_date}
    if archive_dir.exists():
        for p in archive_dir.glob("*.json"):
            if re.match(r"^\d{4}-\d{2}-\d{2}$", p.stem):
                dates.add(p.stem)
    return sorted(dates, reverse=True)


def prune_old_archives(
    archive_dir: Path,
    *,
    reference_date: str,
    retention_days: int = 365,
) -> list[Path]:
    """Delete archive JSON files older than *retention_days* relative to *reference_date*."""
    if retention_days <= 0 or not archive_dir.exists():
        return []
    try:
        ref_dt = datetime.strptime(reference_date, "%Y-%m-%d").date()
    except ValueError:
        return []

    cutoff = ref_dt - timedelta(days=retention_days)
    removed: list[Path] = []
    for p in sorted(archive_dir.glob("*.json")):
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", p.stem):
            continue
        try:
            file_dt = datetime.strptime(p.stem, "%Y-%m-%d").date()
        except ValueError:
            continue
        if file_dt < cutoff:
            p.unlink(missing_ok=True)
            removed.append(p)
            logger.info("Pruned expired archive file: %s", p.name)
    return removed


_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "will", "would", "could", "should",
        "into", "over", "after", "about", "says", "said", "new", "more", "than",
        "amid", "over", "its", "their", "they", "them", "who", "what", "when",
    }
)


def _event_bigrams(text: str) -> set[str]:
    lowered = (text or "").lower()
    tokens: set[str] = set()
    # Latin word tokens (>= 3 chars, excluding stop words) for English headlines
    for word in re.findall(r"[a-z0-9]{3,}", lowered):
        if word not in _EN_STOPWORDS:
            tokens.add(word)
    # CJK character bigrams for Chinese headlines
    cjk_only = "".join(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]+", lowered))
    if len(cjk_only) >= 2:
        tokens.update(cjk_only[i : i + 2] for i in range(len(cjk_only) - 1))
    elif cjk_only:
        tokens.add(cjk_only)
    return tokens


def _is_same_day_duplicate(ev_a: dict[str, Any], ev_b: dict[str, Any]) -> bool:
    """Return True if two same-day events describe the same news story across runs."""
    slug_a = ev_a.get("slug")
    slug_b = ev_b.get("slug")
    if slug_a and slug_a == slug_b:
        return True

    h_a = re.sub(r"[\s\W_]+", "", str(ev_a.get("headline", "")).lower())
    h_b = re.sub(r"[\s\W_]+", "", str(ev_b.get("headline", "")).lower())
    if h_a and h_a == h_b:
        return True

    # URL overlap between articles
    urls_a = {normalize_url(a.get("url", "")) for a in ev_a.get("articles", []) if a.get("url")}
    urls_b = {normalize_url(a.get("url", "")) for a in ev_b.get("articles", []) if a.get("url")}
    if urls_a and urls_b and len(urls_a & urls_b) >= 1:
        return True

    # Character bigram Jaccard similarity on headline
    bg_a = _event_bigrams(str(ev_a.get("headline", "")))
    bg_b = _event_bigrams(str(ev_b.get("headline", "")))
    if bg_a and bg_b:
        jacc = len(bg_a & bg_b) / len(bg_a | bg_b)
        if jacc >= 0.45:
            return True
        ents_a = set(ev_a.get("key_entities", []))
        ents_b = set(ev_b.get("key_entities", []))
        if len(ents_a & ents_b) >= 2 and jacc >= 0.25:
            return True

    return False


def _union_event_articles(
    articles_a: Sequence[dict[str, Any]],
    articles_b: Sequence[dict[str, Any]],
    *,
    lang: str = "zh",
    max_outlets_per_event: int = 12,
) -> list[dict[str, Any]]:
    """Union article dicts from two same-day snapshots of the same event."""
    normalized_all: list[dict[str, Any]] = []
    for art in list(articles_a) + list(articles_b):
        if not isinstance(art, dict):
            continue
        url = str(art.get("url") or "").strip()
        title = str(art.get("title") or "").strip()
        raw_src = str(art.get("source") or "").strip()
        if not title or not url:
            continue
        src = normalize_source_name(raw_src, lang=lang)
        copied = dict(art)
        copied["source"] = src
        copied["url"] = url
        copied["title"] = title
        copied["lead"] = str(art.get("lead") or "")
        copied["published_at"] = str(art.get("published_at") or "")
        normalized_all.append(copied)

    # Deduplicate by normalized URL and by normalized source, preferring direct URL & longer lead
    normalized_all.sort(
        key=lambda a: (
            "news.google.com/rss/articles" not in a["url"],
            len(a["lead"]),
            a["published_at"],
        ),
        reverse=True,
    )
    seen_urls: set[str] = set()
    seen_sources: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for art in normalized_all:
        nu = normalize_url(art["url"])
        src = art["source"]
        if (nu and nu in seen_urls) or src in seen_sources:
            continue
        if nu:
            seen_urls.add(nu)
        seen_sources.add(src)
        deduped.append(art)

    # Filter verbatim portal reprints against non-portal articles
    non_portals = [a for a in deduped if a["source"] not in _PORTAL_OUTLETS]
    if non_portals:
        np_bgs = [_event_bigrams(a["title"]) for a in non_portals]
        np_norms = [re.sub(r"[\s\W_]+", "", a["title"].lower()) for a in non_portals]
        kept_portals: list[dict[str, Any]] = []
        for art in deduped:
            if art["source"] not in _PORTAL_OUTLETS:
                continue
            p_bg = _event_bigrams(art["title"])
            p_norm = re.sub(r"[\s\W_]+", "", art["title"].lower())
            is_reprint = False
            for np_bg, np_norm in zip(np_bgs, np_norms):
                if p_norm and np_norm and (p_norm in np_norm or np_norm in p_norm):
                    is_reprint = True
                    break
                if p_bg and np_bg and (len(p_bg & np_bg) / len(p_bg | np_bg)) >= 0.65:
                    is_reprint = True
                    break
            if not is_reprint:
                kept_portals.append(art)
        filtered = non_portals + kept_portals
    else:
        filtered = deduped

    filtered.sort(
        key=lambda a: (_outlet_priority_tier(a["source"], lang=lang), a["published_at"]),
        reverse=True,
    )
    return filtered[:max_outlets_per_event]


def _merge_day_events(
    existing_events: list[dict[str, Any]],
    new_events: list[dict[str, Any]],
    *,
    lang: str = "zh",
    max_outlets_per_event: int = 12,
    reanalyze_fn: Callable[[list[dict[str, Any]], dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Merge same-day runs by unioning distinct outlets and preserving published slugs."""
    def _ev_rank(ev: dict[str, Any]) -> tuple[int, str]:
        return (int(ev.get("source_count", 0)), str(ev.get("updated_at", "")))

    # Each slot: [base_ev (preserves existing slug/event_id), best_ev, union_articles, max_single_count, dirty]
    slots: list[list[Any]] = []

    def _fold(ev: dict[str, Any], *, from_existing: bool) -> None:
        if not ev.get("slug"):
            return
        for slot in slots:
            base_ev, best_ev, union_arts, max_single, _ = slot
            if _is_same_day_duplicate(ev, base_ev) or _is_same_day_duplicate(ev, best_ev):
                merged_arts = _union_event_articles(
                    union_arts,
                    ev.get("articles") or [],
                    lang=lang,
                    max_outlets_per_event=max_outlets_per_event,
                )
                slot[2] = merged_arts
                slot[3] = max(max_single, int(ev.get("source_count", 0)))
                if _ev_rank(ev) > _ev_rank(best_ev):
                    slot[1] = ev
                slot[4] = True
                return
        ev_arts = _union_event_articles(
            ev.get("articles") or [],
            [],
            lang=lang,
            max_outlets_per_event=max_outlets_per_event,
        )
        slots.append([ev, ev, ev_arts, int(ev.get("source_count", 0)), False])

    # Seed existing events first so already-published slugs/event_ids are preserved
    for ev in sorted(existing_events, key=_ev_rank, reverse=True):
        _fold(ev, from_existing=True)
    for ev in sorted(new_events, key=_ev_rank, reverse=True):
        _fold(ev, from_existing=False)

    merged: list[dict[str, Any]] = []
    for base_ev, best_ev, union_arts, max_single, dirty in slots:
        chosen = best_ev
        if dirty and len(union_arts) > max_single and reanalyze_fn is not None:
            try:
                reanalyzed = reanalyze_fn(union_arts, base_ev)
                reanalyzed = dict(reanalyzed)
                reanalyzed["slug"] = base_ev["slug"]
                if base_ev.get("event_id"):
                    reanalyzed["event_id"] = base_ev["event_id"]
                chosen = reanalyzed
                logger.info(
                    "Merged same-day event '%s': %d -> %d outlets.",
                    base_ev.get("slug", ""),
                    max_single,
                    int(chosen.get("source_count", len(union_arts))),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed re-analyzing merged event '%s'; keeping higher-coverage snapshot: %s",
                    base_ev.get("slug", ""),
                    exc,
                )
                chosen = best_ev

        if chosen is not base_ev and chosen.get("slug") != base_ev.get("slug"):
            chosen = dict(chosen)
            chosen["slug"] = base_ev["slug"]
            if base_ev.get("event_id"):
                chosen["event_id"] = base_ev["event_id"]
        merged.append(chosen)

    merged.sort(key=_ev_rank, reverse=True)
    return merged


def validate_snapshot_payload(payload: dict[str, Any]) -> list[str]:
    """Validate snapshot JSON shape to prevent corrupt data from reaching the static frontend."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["Snapshot root must be a JSON object."]

    for req_key in ("date", "generated_at", "event_count", "available_dates", "events"):
        if req_key not in payload:
            errors.append(f"Missing snapshot key '{req_key}'.")

    events = payload.get("events")
    if not isinstance(events, list):
        errors.append("'events' must be a list.")
        return errors

    for i, ev in enumerate(events):
        if not isinstance(ev, dict):
            errors.append(f"events[{i}] must be a dict.")
            continue
        for k in ("slug", "date", "headline", "neutral_summary", "sources", "articles", "metrics"):
            if k not in ev:
                errors.append(f"events[{i}] missing '{k}'.")
        if not isinstance(ev.get("articles"), list) or len(ev.get("articles", [])) == 0:
            errors.append(f"events[{i}] must have non-empty 'articles'.")
        if not isinstance(ev.get("metrics"), dict):
            errors.append(f"events[{i}].metrics must be a dict.")
    return errors


def write_events_output(
    events: list[dict[str, Any]],
    *,
    output_path: Path,
    archive_dir: Path,
    date_str: str | None = None,
    allow_empty: bool = False,
    merge_existing: bool = True,
    retention_days: int = 365,
    feed_stats: dict[str, Any] | None = None,
    lang: str = "zh",
    max_outlets_per_event: int = 12,
    max_events: int | None = None,
    reanalyze_fn: Callable[[list[dict[str, Any]], dict[str, Any]], dict[str, Any]] | None = None,
) -> Path | None:
    """Write ``events.json`` and ``archive/YYYY-MM-DD.json`` (merging same-day runs)."""
    taipei_now = datetime.now(_TAIPEI_TZ)
    resolved_date = date_str or taipei_now.strftime("%Y-%m-%d")

    if not events and not allow_empty and output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if existing.get("events"):
                logger.warning(
                    "No events clustered in this run; preserving existing non-empty %s.",
                    output_path,
                )
                return None
        except Exception:  # noqa: BLE001
            pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    prune_old_archives(archive_dir, reference_date=resolved_date, retention_days=retention_days)
    archive_path = archive_dir / f"{resolved_date}.json"

    final_events = list(events)
    if merge_existing and archive_path.exists():
        try:
            prev_payload = json.loads(archive_path.read_text(encoding="utf-8"))
            prev_events = prev_payload.get("events", [])
            if isinstance(prev_events, list) and prev_events:
                final_events = _merge_day_events(
                    prev_events,
                    final_events,
                    lang=lang,
                    max_outlets_per_event=max_outlets_per_event,
                    reanalyze_fn=reanalyze_fn,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not merge existing %s: %s", archive_path, exc)

    if max_events is not None and max_events > 0 and len(final_events) > max_events:
        final_events = final_events[:max_events]

    available_dates = _scan_available_dates(archive_dir, resolved_date)
    payload: dict[str, Any] = {
        "date": resolved_date,
        "generated_at": taipei_now.isoformat(timespec="seconds"),
        "event_count": len(final_events),
        "available_dates": available_dates,
        "events": final_events,
    }
    if feed_stats is not None:
        payload["feed_stats"] = feed_stats

    schema_errors = validate_snapshot_payload(payload)
    if schema_errors:
        raise ValueError(f"Snapshot schema validation failed: {schema_errors[:3]}")

    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    for target in (output_path, archive_path):
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    logger.info(
        "Wrote %d event(s) (%d new) to %s and %s.",
        len(final_events),
        len(events),
        output_path,
        archive_path,
    )
    return archive_path


def build_sample_events(date_str: str | None = None) -> list[dict[str, Any]]:
    """Build deterministic Traditional Chinese sample events for offline verification."""
    from news_deframe.schemas import EntityModifier, SVORecord

    resolved_date = date_str or datetime.now(_TAIPEI_TZ).strftime("%Y-%m-%d")
    now_iso = f"{resolved_date}T08:00:00+08:00"

    sample_batches = [
        {
            "headline": "立法院三讀通過能源轉型與電價審議條例修正案",
            "items": [
                EventArticleInput(
                    title="立法院三讀通過能源轉型修正案 經濟部將定期公開電價公式",
                    lead="立法院今日三讀通過能源轉型與電價審議條例修正案，要求經濟部定期公開電價審議計算公式與成本結構。朝野黨團在表決前針對核電延役與再生能源比例進行多輪協商。",
                    source="中央社",
                    url="https://www.cna.com.tw/news/aipl/sample-energy-01.aspx",
                    published_at=now_iso,
                ),
                EventArticleInput(
                    title="在野黨聯手強推電價條例修法 經濟部遭限縮調整空間",
                    lead="在野黨今日在立法院以人數優勢強勢通過電價審議條例修正案，經濟部電價調整權限遭到限縮。執政黨團批評修法草率，恐影響台電財務穩定。",
                    source="自由時報",
                    url="https://news.ltn.com.tw/news/politics/sample-energy-02",
                    published_at=now_iso,
                ),
                EventArticleInput(
                    title="電價審議透明化修法過關 產業界籲政府穩定供電並檢討能源配比",
                    lead="立法院今三讀通過電價審議條例修正案，未來電價調整須公開完整審議紀錄。工商團體對此表達肯定，呼籲行政院儘速提出長期穩定供電方案。",
                    source="聯合新聞網",
                    url="https://udn.com/news/story/sample-energy-03",
                    published_at=now_iso,
                ),
            ],
            "parsed": [
                ParsedArticle(
                    article_id="中央社",
                    sentences=[
                        "立法院今日三讀通過能源轉型與電價審議條例修正案，要求經濟部定期公開電價審議計算公式與成本結構。",
                        "朝野黨團在表決前針對核電延役與再生能源比例進行多輪協商。",
                    ],
                    svo_records=[
                        SVORecord(sentence="立法院今日三讀通過能源轉型與電價審議條例修正案", verb="通過", subjects=["立法院"], objects=["修正案"], is_passive=False),
                        SVORecord(sentence="要求經濟部定期公開電價審議計算公式", verb="公開", subjects=["經濟部"], objects=["公式"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="立法院", entity_type="ORG", modifiers=[]),
                        EntityModifier(entity_name="經濟部", entity_type="ORG", modifiers=["定期"]),
                        EntityModifier(entity_name="修正案", entity_type="EVENT_NOUN", modifiers=["能源轉型"]),
                    ],
                ),
                ParsedArticle(
                    article_id="自由時報",
                    sentences=[
                        "在野黨今日在立法院以人數優勢強勢通過電價審議條例修正案，經濟部電價調整權限遭到限縮。",
                        "執政黨團批評修法草率，恐影響台電財務穩定。",
                    ],
                    svo_records=[
                        SVORecord(sentence="在野黨今日在立法院以人數優勢強勢通過電價審議條例修正案", verb="通過", subjects=["在野黨"], objects=["修正案"], is_passive=False),
                        SVORecord(sentence="經濟部電價調整權限遭到限縮", verb="限縮", subjects=["經濟部"], objects=[], is_passive=True, voice_markers=["遭"]),
                        SVORecord(sentence="執政黨團批評修法草率", verb="批評", subjects=["執政黨團"], objects=["修法"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="在野黨", entity_type="ORG", modifiers=["強勢"]),
                        EntityModifier(entity_name="經濟部", entity_type="ORG", modifiers=["限縮"]),
                        EntityModifier(entity_name="修法", entity_type="EVENT_NOUN", modifiers=["草率"]),
                    ],
                ),
                ParsedArticle(
                    article_id="聯合新聞網",
                    sentences=[
                        "立法院今三讀通過電價審議條例修正案，未來電價調整須公開完整審議紀錄。",
                        "工商團體對此表達肯定，呼籲行政院儘速提出長期穩定供電方案。",
                    ],
                    svo_records=[
                        SVORecord(sentence="立法院今三讀通過電價審議條例修正案", verb="通過", subjects=["立法院"], objects=["修正案"], is_passive=False),
                        SVORecord(sentence="工商團體對此表達肯定", verb="表達", subjects=["工商團體"], objects=["肯定"], is_passive=False),
                        SVORecord(sentence="呼籲行政院儘速提出長期穩定供電方案", verb="提出", subjects=["行政院"], objects=["方案"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="立法院", entity_type="ORG", modifiers=[]),
                        EntityModifier(entity_name="行政院", entity_type="ORG", modifiers=["長期穩定"]),
                        EntityModifier(entity_name="修正案", entity_type="EVENT_NOUN", modifiers=["透明化"]),
                    ],
                ),
            ],
        },
        {
            "headline": "央行宣布維持政策利率不變 同步調整第七波房市信用管制措施",
            "items": [
                EventArticleInput(
                    title="央行理監事會決議利率連三凍 維持房市選擇性信用管制",
                    lead="中央銀行今日召開理監事聯席會議，決議維持重貼現率不變，並持續追蹤不動產貸款集中度。央行表示將視通膨與國際金融情勢靈活調整貨幣政策。",
                    source="中央社",
                    url="https://www.cna.com.tw/news/afe/sample-cbc-01.aspx",
                    published_at=now_iso,
                ),
                EventArticleInput(
                    title="央行利率按兵不動 房仲業嘆購屋族持續遭緊縮銀根衝擊",
                    lead="中央銀行今日宣布利率維持不變，但未鬆綁房市信用管制。房仲業者指出，首購族與換屋族核貸條件仍受嚴格限制，市場交易量恐繼續萎縮。",
                    source="ETtoday",
                    url="https://finance.ettoday.net/news/sample-cbc-02",
                    published_at=now_iso,
                ),
                EventArticleInput(
                    title="抑制房市過熱 央行堅守信用管制並緊盯銀行放款風險",
                    lead="為防範金融機構過度集中不動產放款，中央銀行今日決議利率不變且維持信用管制措施。金融學者認為此舉有助降低系統性風險，避免房價泡沫擴大。",
                    source="風傳媒",
                    url="https://www.storm.mg/article/sample-cbc-03",
                    published_at=now_iso,
                ),
            ],
            "parsed": [
                ParsedArticle(
                    article_id="中央社",
                    sentences=[
                        "中央銀行今日召開理監事聯席會議，決議維持重貼現率不變，並持續追蹤不動產貸款集中度。",
                        "央行表示將視通膨與國際金融情勢靈活調整貨幣政策。",
                    ],
                    svo_records=[
                        SVORecord(sentence="中央銀行今日召開理監事聯席會議", verb="召開", subjects=["中央銀行"], objects=["會議"], is_passive=False),
                        SVORecord(sentence="決議維持重貼現率不變", verb="維持", subjects=["中央銀行"], objects=["重貼現率"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="中央銀行", entity_type="ORG", modifiers=["靈活"]),
                        EntityModifier(entity_name="信用管制", entity_type="EVENT_NOUN", modifiers=["選擇性"]),
                    ],
                ),
                ParsedArticle(
                    article_id="ETtoday",
                    sentences=[
                        "中央銀行今日宣布利率維持不變，但未鬆綁房市信用管制。",
                        "房仲業者指出，首購族與換屋族核貸條件仍受嚴格限制，市場交易量恐繼續萎縮。",
                    ],
                    svo_records=[
                        SVORecord(sentence="中央銀行今日宣布利率維持不變", verb="宣布", subjects=["中央銀行"], objects=["利率"], is_passive=False),
                        SVORecord(sentence="首購族與換屋族核貸條件仍受嚴格限制", verb="限制", subjects=["首購族"], objects=[], is_passive=True, voice_markers=["受"]),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="中央銀行", entity_type="ORG", modifiers=[]),
                        EntityModifier(entity_name="信用管制", entity_type="EVENT_NOUN", modifiers=["嚴格"]),
                        EntityModifier(entity_name="首購族", entity_type="NORP", modifiers=["緊縮"]),
                    ],
                ),
                ParsedArticle(
                    article_id="風傳媒",
                    sentences=[
                        "為防範金融機構過度集中不動產放款，中央銀行今日決議利率不變且維持信用管制措施。",
                        "金融學者認為此舉有助降低系統性風險，避免房價泡沫擴大。",
                    ],
                    svo_records=[
                        SVORecord(sentence="中央銀行今日決議利率不變且維持信用管制措施", verb="維持", subjects=["中央銀行"], objects=["信用管制措施"], is_passive=False),
                        SVORecord(sentence="此舉有助降低系統性風險", verb="降低", subjects=["中央銀行"], objects=["風險"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="中央銀行", entity_type="ORG", modifiers=["堅守"]),
                        EntityModifier(entity_name="信用管制", entity_type="EVENT_NOUN", modifiers=["防範"]),
                    ],
                ),
            ],
        },
        {
            "headline": "衛福部啟動健保點值保障試辦計畫 醫界與付費者代表意見分歧",
            "items": [
                EventArticleInput(
                    title="衛福部公布健保點值保障方案 預計下半年分區試辦",
                    lead="衛生福利部今日公布健保點值保障試辦計畫，規劃針對急重症科別優先補貼，並同步檢討藥價差與重複檢驗項目。",
                    source="公視",
                    url="https://news.pts.org.tw/article/sample-nhi-01",
                    published_at=now_iso,
                ),
                EventArticleInput(
                    title="醫界憂健保總額遭稀釋 呼籲政府直接編列公務預算補足",
                    lead="針對衛福部健保點值試辦方案，基層診所與醫院代表指出，若未額外編列公務預算，點值保障恐使其他科別點值被進一步稀釋。",
                    source="聯合新聞網",
                    url="https://udn.com/news/story/sample-nhi-02",
                    published_at=now_iso,
                ),
                EventArticleInput(
                    title="健保改革啟動！衛福部推急重症優先保障 消基會促公開財務",
                    lead="衛福部推動健保點值保障試辦計畫，優先強化急重症醫療給付。消基會提醒政府應確保改革不轉嫁為保費調漲，並公開健保財務精算報告。",
                    source="三立新聞網",
                    url="https://www.setn.com/News.aspx?NewsID=sample-nhi-03",
                    published_at=now_iso,
                ),
            ],
            "parsed": [
                ParsedArticle(
                    article_id="公視",
                    sentences=[
                        "衛生福利部今日公布健保點值保障試辦計畫，規劃針對急重症科別優先補貼，並同步檢討藥價差與重複檢驗項目。",
                    ],
                    svo_records=[
                        SVORecord(sentence="衛生福利部今日公布健保點值保障試辦計畫", verb="公布", subjects=["衛福部"], objects=["試辦計畫"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="衛福部", entity_type="ORG", modifiers=["優先"]),
                        EntityModifier(entity_name="健保點值", entity_type="EVENT_NOUN", modifiers=["保障"]),
                    ],
                ),
                ParsedArticle(
                    article_id="聯合新聞網",
                    sentences=[
                        "針對衛福部健保點值試辦方案，基層診所與醫院代表指出，若未額外編列公務預算，點值保障恐使其他科別點值被進一步稀釋。",
                    ],
                    svo_records=[
                        SVORecord(sentence="點值保障恐使其他科別點值被進一步稀釋", verb="稀釋", subjects=["健保點值"], objects=[], is_passive=True, voice_markers=["被"]),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="衛福部", entity_type="ORG", modifiers=[]),
                        EntityModifier(entity_name="健保點值", entity_type="EVENT_NOUN", modifiers=["稀釋"]),
                    ],
                ),
                ParsedArticle(
                    article_id="三立新聞網",
                    sentences=[
                        "衛福部推動健保點值保障試辦計畫，優先強化急重症醫療給付。",
                        "消基會提醒政府應確保改革不轉嫁為保費調漲，並公開健保財務精算報告。",
                    ],
                    svo_records=[
                        SVORecord(sentence="衛福部推動健保點值保障試辦計畫", verb="推動", subjects=["衛福部"], objects=["試辦計畫"], is_passive=False),
                        SVORecord(sentence="消基會提醒政府應確保改革不轉嫁為保費調漲", verb="提醒", subjects=["消基會"], objects=["政府"], is_passive=False),
                    ],
                    entity_modifiers=[
                        EntityModifier(entity_name="衛福部", entity_type="ORG", modifiers=["強化"]),
                        EntityModifier(entity_name="健保點值", entity_type="EVENT_NOUN", modifiers=["優先保障"]),
                    ],
                ),
            ],
        },
    ]

    # Deterministic keyword embedder so --seed-sample works even without PyTorch locally
    def _sample_embed(sentences: list[str]) -> np.ndarray:
        keywords = [
            ["修正案", "電價", "能源", "通過"],
            ["協商", "供電", "修法", "草率"],
            ["利率", "中央銀行", "央行", "不變"],
            ["信用管制", "房市", "核貸", "風險"],
            ["健保", "點值", "試辦", "急重症"],
            ["預算", "稀釋", "財務", "保費"],
        ]
        dim = len(keywords) + 2
        mat = np.zeros((len(sentences), dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            matched = False
            for j, kws in enumerate(keywords):
                if any(k in s for k in kws):
                    mat[i, j] = 1.0
                    matched = True
            if not matched:
                mat[i, -1] = 1.0
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat

    results: list[dict[str, Any]] = []
    for batch in sample_batches:
        results.append(
            analyze_event_articles(
                batch["items"],
                date=resolved_date,
                headline=batch["headline"],
                parsed_articles=batch["parsed"],
                embed_fn=_sample_embed,
            )
        )
    return results


# ── CLI Entry Point ───────────────────────────────────────────────────────────


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Fetch RSS news, cluster hot events, and run news-deframe analysis."
    )
    parser.add_argument(
        "--lang",
        choices=["zh", "en"],
        default="zh",
        help="Edition language ('zh' for Taiwan Chinese, 'en' for English world/economy/society).",
    )
    parser.add_argument("--hours", type=int, default=12, help="Lookback window in hours.")
    parser.add_argument("--min-sources", type=int, default=3, help="Minimum distinct outlets per event.")
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.32,
        help="Cosine distance threshold for AgglomerativeClustering.",
    )
    parser.add_argument("--entity-weight", type=float, default=0.25, help="Proper noun overlap weight [0, 1].")
    parser.add_argument("--max-articles", type=int, default=1200, help="Max articles to embed/cluster.")
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Max events to output (defaults to 30 for zh, 50 for en).",
    )
    parser.add_argument("--no-fetch-pages", action="store_true", help="Skip fetching article HTML pages.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--date", type=str, default=None, help="Override YYYY-MM-DD output date.")
    parser.add_argument("--retention-days", type=int, default=365, help="Delete archive files older than N days (<=0 disables).")
    parser.add_argument("--allow-empty", action="store_true", help="Allow overwriting with empty events list.")
    parser.add_argument("--replace-day", action="store_true", help="Overwrite same-day archive instead of merging morning/evening runs.")
    parser.add_argument("--no-expand-clusters", action="store_true", help="Skip expanding clusters via Google News RSS search.")
    parser.add_argument("--max-outlets-per-event", type=int, default=12, help="Maximum outlets kept per expanded event.")
    parser.add_argument("--seed-sample", action="store_true", help="Generate deterministic sample events offline.")
    args = parser.parse_args(argv)

    lang: str = args.lang
    max_events: int = args.max_events if args.max_events is not None else (50 if lang == "en" else 30)
    output_path: Path = args.output or (
        _REPO_ROOT / "data" / "en" / "events.json" if lang == "en" else _REPO_ROOT / "data" / "events.json"
    )
    archive_dir: Path = args.archive_dir or (
        _REPO_ROOT / "data" / "en" / "archive" if lang == "en" else _REPO_ROOT / "data" / "archive"
    )
    out_tz = timezone.utc if lang == "en" else _TAIPEI_TZ
    taipei_date = args.date or datetime.now(out_tz).strftime("%Y-%m-%d")

    if args.seed_sample:
        events = build_sample_events(date_str=taipei_date)
        write_events_output(
            events,
            output_path=output_path,
            archive_dir=archive_dir,
            date_str=taipei_date,
            allow_empty=True,
            merge_existing=not args.replace_day,
            retention_days=args.retention_days,
        )
        return 0

    feed_stats: dict[str, Any] = {}
    items = fetch_taiwan_news(
        hours=args.hours,
        max_articles=args.max_articles,
        fetch_pages=not args.no_fetch_pages,
        stats_out=feed_stats,
        lang=lang,
    )
    feeds_total = feed_stats.get("feeds_total", 0)
    feeds_succeeded = feed_stats.get("feeds_succeeded", 0)
    feeds_failed = feed_stats.get("feeds_failed", 0)
    if feeds_total > 0 and (
        feeds_succeeded == 0 or (feeds_failed / feeds_total > 0.7 and len(items) < 20)
    ):
        logger.error(
            "Pipeline aborted: severe RSS failure (%d/%d feeds failed, only %d items fetched).",
            feeds_failed,
            feeds_total,
            len(items),
        )
        return 1

    if not items:
        logger.warning("No news items fetched in the past %d hours.", args.hours)
        write_events_output(
            [],
            output_path=output_path,
            archive_dir=archive_dir,
            date_str=taipei_date,
            allow_empty=args.allow_empty,
            merge_existing=not args.replace_day,
            retention_days=args.retention_days,
            feed_stats=feed_stats,
        )
        return 0

    clusters = cluster_news_events(
        items,
        distance_threshold=args.distance_threshold,
        min_sources=args.min_sources,
        entity_weight=args.entity_weight,
        max_events=max_events,
        lang=lang,
    )
    logger.info("Found %d hot event cluster(s) with >= %d outlets.", len(clusters), args.min_sources)

    if not args.no_expand_clusters and clusters:
        clusters = expand_clusters_via_google_news(
            clusters,
            hours=args.hours,
            lang=lang,
            max_outlets_per_event=args.max_outlets_per_event,
        )

    if not args.no_fetch_pages and clusters:
        enrich_cluster_leads(clusters)
        deduped_clusters: list[list[RawNewsItem]] = []
        for cl in clusters:
            cleaned_cl = _dedupe_cluster_after_enrichment(cl, min_sources=args.min_sources)
            if cleaned_cl:
                deduped_clusters.append(cleaned_cl)
        clusters = deduped_clusters

    # Batch-parse all expanded or lead-updated articles once via nlp.pipe instead of
    # falling back to slow single-article transformer calls inside analyze_event_articles.
    to_parse = [it for cl in clusters for it in cl if it.parsed_article is None]
    if to_parse:
        logger.info("Batch-parsing %d new/updated cluster article(s) via spaCy nlp.pipe.", len(to_parse))
        _extract_entities_and_cache_parses(to_parse, lang=lang)

    analyzed_events: list[dict[str, Any]] = []
    for idx, cluster_items in enumerate(clusters, start=1):
        inputs = [
            EventArticleInput(
                title=it.title,
                lead=it.lead,
                source=it.source,
                url=it.url,
                published_at=it.published_at.astimezone(out_tz).isoformat(timespec="seconds"),
                article_id=it.source,
            )
            for it in cluster_items
        ]
        cached_parsed = [it.parsed_article for it in cluster_items]
        try:
            event_dict = analyze_event_articles(
                inputs,
                date=taipei_date,
                parsed_articles=cached_parsed if any(p is not None for p in cached_parsed) else None,
                lang=lang,
            )
            if not _is_coherent_analyzed_event(event_dict):
                logger.warning(
                    "Dropping incoherent cluster #%d (%s: shared_claims=0 & disconnected headlines).",
                    idx,
                    event_dict.get("slug", ""),
                )
                continue
            analyzed_events.append(event_dict)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed analyzing cluster #%d: %s", idx, exc)

    def _reanalyze_merged(
        merged_articles: list[dict[str, Any]],
        base_ev: dict[str, Any],
    ) -> dict[str, Any]:
        inputs = [
            EventArticleInput(
                title=str(a["title"]),
                lead=str(a.get("lead") or ""),
                source=str(a["source"]),
                url=str(a["url"]),
                published_at=str(a.get("published_at") or f"{taipei_date}T00:00:00+08:00"),
                article_id=str(a["source"]),
            )
            for a in merged_articles
        ]
        return analyze_event_articles(
            inputs,
            event_id=str(base_ev.get("event_id") or base_ev["slug"]),
            slug=str(base_ev["slug"]),
            date=taipei_date,
            lang=lang,
        )

    write_events_output(
        analyzed_events,
        output_path=output_path,
        archive_dir=archive_dir,
        date_str=taipei_date,
        allow_empty=args.allow_empty,
        merge_existing=not args.replace_day,
        retention_days=args.retention_days,
        feed_stats=feed_stats,
        lang=lang,
        max_outlets_per_event=args.max_outlets_per_event,
        max_events=max_events,
        reanalyze_fn=_reanalyze_merged,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
