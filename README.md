# news-deframe · 新聞解構工具

<img width="1891" height="943" alt="news-deframe preview" src="https://github.com/user-attachments/assets/fade3e2c-cf13-4a48-91d4-9eaa2f39008b" />

> **Objective structural comparison of how news outlets frame the same event.**
>
> Live site: **[https://news-deframe.august0422.com](https://news-deframe.august0422.com)**

`news-deframe` (**新聞解構工具**) is a bilingual NLP toolkit and zero-server automated static web platform for examining how news coverage differs across outlets. Rather than assigning bias scores or deciding which source is more objective, it surfaces **observable linguistic evidence**: framing clusters, cross-outlet wording and verb differences, and shared vs. single-outlet claim coverage.

---

## Philosophy

> **news-deframe exposes framing evidence; humans interpret it.**

Framing is contextual. A structural difference alone does not establish bias, intent, accuracy, or truthfulness.

`news-deframe` deliberately does **not** conclude that:
* an outlet is biased or objective;
* a rare claim is false or suspicious;
* a widely reported claim is necessarily true;
* an absent claim was intentionally omitted;
* a framing cluster represents a political or ideological stance.

---

## Architecture Overview

This repository combines two complementary ways to use `news-deframe`:

1. **Automated Daily Taiwan News Site (`新聞解構工具`)**
   * **GitHub Actions** (`.github/workflows/daily_update.yml`) runs twice daily (**06:00** & **18:00** `Asia/Taipei`) to fetch Taiwan RSS feeds, cluster hot events covered by 3+ distinct outlets, analyze them with `news-deframe`, and commit static JSON snapshots to `data/`.
   * **Astro + TypeScript** (`web/`) builds a pure static, SEO-friendly website (`/` homepage, `/event/[slug]` per-event comparison pages, `/archive` & `/archive/[date]`, `/methodology`, `/rss.xml`, `/sitemap.xml`, `/robots.txt`) deployed at zero cost on **Vercel**.
2. **Local CLI, Browser UI & Python Library**
   * Run `news-deframe --ui` for a local drag-and-drop browser interface, or use `news-deframe analyze` / `news-deframe diff` on local `.txt` articles in Traditional Chinese, Simplified Chinese, or English.

```text
Taiwan RSS Feeds ──▶ scripts/fetch_and_cluster.py ──▶ news_deframe.analysis.pipeline
                     (MiniLM-L12-v2 + NER overlap       (zhconv 1-to-1 alignment +
                      + AgglomerativeClustering)         zh_core_web_trf SVO/claims)
                                                               │
                                                               ▼
Vercel Static Deploy ◀── web/ (Astro SSG + SEO + RSS) ◀── data/events.json
                                                          data/archive/YYYY-MM-DD.json
```

---

## Features

| Capability | Static Web (`web/`) | CLI / `--ui` | Description |
| --- | :---: | :---: | --- |
| **Daily Taiwan News Pipeline** | ✓ | — | Fetches major Taiwan RSS & Google News TW feeds (12h half-day window) |
| **Multilingual Event Clustering** | ✓ | — | `paraphrase-multilingual-MiniLM-L12-v2` + proper-noun overlap + `AgglomerativeClustering` (`>= 3` outlets) |
| **Traditional Chinese Alignment** | ✓ | ✓ | 1-to-1 `zhconv` alignment before `zh_core_web_trf` + boundary repair for clean Traditional Chinese parsing |
| **Framing Clusters** | ✓ | ✓ | Groups articles with similar structural framing profiles upfront |
| **Wording & Verb Comparison** | ✓ | ✓ | Compares evaluative modifiers (`amod`/`advmod`) and key verbs across outlets |
| **Claim Coverage & Consensus** | ✓ | ✓ | Separates multi-outlet shared claims from single-outlet details |
| **SEO Pages, RSS & Archives** | ✓ | — | Static `/event/[slug]` pages with OG/JSON-LD, `sitemap.xml`, `robots.txt`, `/rss.xml`, and 365-day archives |
| **Local Pairwise `diff` & `analyze`** | — | ✓ | Compare 2+ local `.txt` files via terminal or built-in `--ui` server |

---

## Requirements & Models

* **Python 3.10+** (GitHub Actions pins **Python 3.11** with CPU-only PyTorch)
* **Node.js 20+** (for building `web/`)

NLP and embedding models are downloaded automatically on first use:

| Model | Purpose |
| --- | --- |
| `zh_core_web_trf` | Chinese NLP pipeline (spaCy) |
| `en_core_web_trf` | English NLP pipeline (spaCy) |
| `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual semantic embeddings (`sentence-transformers`) |

> **Traditional Chinese Parsing (`spacy_loader.py`)**: Because `zh_core_web_trf` is trained on Simplified Chinese, `news-deframe` maps Traditional Chinese characters 1-to-1 to Simplified via `zhconv` before running spaCy, repairs cross-token entity/numeral boundaries, and maps all tokens and spans back to exact original Traditional Chinese offsets.

---

## Automated Daily Pipeline (`scripts/fetch_and_cluster.py`)

### Installation

```bash
git clone https://github.com/422August/news-deframe.git
cd news-deframe

# Core package (CLI + Browser UI)
pip install -e .

# Full pipeline (includes scikit-learn, feedparser, beautifulsoup4, httpx, googlenewsdecoder)
pip install -e ".[pipeline]"
```

### Running the Fetcher & Analyzer

```bash
python scripts/fetch_and_cluster.py \
  --hours 12 \
  --min-sources 3 \
  --distance-threshold 0.34 \
  --max-events 30 \
  --retention-days 365 \
  --output data/events.json \
  --archive-dir data/archive
```

Key behaviors:
* **3+ Outlets Minimum**: Single-outlet exclusives and 2-outlet pairs are filtered out; events with more outlets (including `5+` hot-topic events) are prioritized first.
* **Morning & Evening Merge**: Runs in the same day merge into `data/events.json` and `data/archive/YYYY-MM-DD.json` (deduplicating by `slug`, normalized headline, article URL overlap, and headline similarity, keeping the higher-coverage snapshot; use `--replace-day` to overwrite).
* **365-Day Retention**: Archive files older than 365 days are pruned automatically.
* **Offline Sample Seed**: Run `python scripts/fetch_and_cluster.py --seed-sample` to generate deterministic sample JSON data without network/model downloads.

### GitHub Actions Schedule (`.github/workflows/daily_update.yml`)

* Runs automatically at **05:47** and **17:47** (`Asia/Taipei`, UTC `47 21 * * *` and `47 9 * * *` so updates land around **06:00** & **18:00**), plus manual **`workflow_dispatch`**.
* Caches `.venv` (including CPU PyTorch & `zh_core_web_trf`) and `~/.cache/huggingface` / `~/.cache/torch`.
* Commits updated `data/` snapshots back to `main` (`permissions: contents: write`).

---

## Static SEO Frontend (`web/`)

Built with **Astro 5 + TypeScript** (`output: 'static'`, zero backend server).

### Pages & Endpoints
* `/` — Latest day's hot news events, framing cluster summaries, and core wording/claim highlights
* `/event/[slug]` — Dedicated static SEO page per event with `<title>`, `<meta name="description">`, Open Graph, `NewsArticle` + `BreadcrumbList` JSON-LD, Framing Clusters overview, outlet comparison table, wording differences, and claim coverage
* `/archive` & `/archive/[date]` — Daily historical archive index and per-day event listings
* `/methodology` — Methodology and design principles
* `/rss.xml` — RSS 2.0 feed of the latest events
* `/sitemap.xml` & `/robots.txt` — Auto-generated search engine indexing files

### Local Development & Build

```bash
cd web
npm install
npm run check   # TypeScript check (tsc --noEmit)
npm run build   # Generates static files in web/dist/
npm run preview
```

### Zero-Cost Vercel Deployment

* **Root Directory**: `web`
* **Framework Preset**: `Astro`
* **Build Command**: `npm run build`
* **Output Directory**: `dist`
* **Environment Variable**: `SITE_URL=https://news-deframe.august0422.com`

---

## Local CLI & Browser UI

The original local upload UI and CLI tools remain fully available:

### Browser UI (`--ui`)

```bash
news-deframe --ui
# Custom port / host:
news-deframe --ui --host 0.0.0.0 --port 9090
```

Launches a local web UI (`http://127.0.0.1:8080`) using Python's built-in `http.server` where you can upload `.txt` files for `diff` or `analyze`.

### Event Analysis (`analyze`)

```bash
# Analyze all .txt files in a folder
news-deframe analyze articles/event_001/

# Inspect claim-level evidence or technical diagnostics
news-deframe analyze articles/event_001/ --details
news-deframe analyze articles/event_001/ --verbose

# Export structured JSON
news-deframe analyze articles/event_001/ --format json -o report.json
```

### Pairwise Comparison (`diff`)

```bash
news-deframe diff article_a.txt article_b.txt --threshold 0.60
news-deframe diff article_a.txt article_b.txt --format json -o diff.json
```

### Python API (`analyze_event_articles`)

```python
from news_deframe import analyze_event_articles

result = analyze_event_articles([
    {
        "title": "Headline A",
        "lead": "First two lead paragraphs...",
        "source": "Outlet A",
        "url": "https://example.com/a",
        "published_at": "2026-11-30T08:00:00+08:00",
    },
    {
        "title": "Headline B",
        "lead": "First two lead paragraphs...",
        "source": "Outlet B",
        "url": "https://example.com/b",
        "published_at": "2026-11-30T08:05:00+08:00",
    },
])
```

---

## Repository Structure

```text
news-deframe/
├── .github/workflows/
│   ├── ci.yml                    # CI unit tests, pipeline smoke test, and web build check
│   ├── daily_update.yml          # Scheduled 06:00 & 18:00 TW news fetch + analysis
│   └── publish.yml               # PyPI package publishing workflow
├── data/
│   ├── events.json               # Latest daily events snapshot
│   └── archive/YYYY-MM-DD.json   # Daily historical snapshots (365-day retention)
├── scripts/
│   └── fetch_and_cluster.py      # RSS fetcher, MiniLM+NER clustering, JSON writer
├── src/news_deframe/
│   ├── analysis/                 # Claims, entity matrix, framing clusters, consensus, pipeline
│   ├── diff/                     # Semantic sentence aligner & pairwise coverage
│   ├── evaluation/               # Gold dataset evaluation metrics
│   ├── formatters/               # Rich console & JSON exporters
│   ├── parser/                   # Traditional/Simplified spaCy loader, SVO, entities, cleaner
│   ├── ui/                       # Built-in local upload web UI (--ui)
│   ├── cli.py                    # CLI entry point
│   └── schemas.py                # Pydantic v2 schemas
├── web/                          # Astro + TypeScript static SEO site
│   ├── public/                   # og-cover.png, favicon.svg
│   └── src/
│       ├── layouts/BaseLayout.astro
│       ├── lib/                  # Types & JSON data loaders
│       ├── pages/                # index, event/[slug], archive, methodology, rss/sitemap/robots
│       └── styles/global.css
└── pyproject.toml
```

---

## Limitations

`news-deframe` performs computational linguistic analysis and should not be treated as an automated fact-checker or political-bias classifier. Semantic similarity does not guarantee claim equivalence, and dependency/NER extraction can occasionally split or misclassify complex headlines. Results should be treated as analytical signals alongside the original articles.

---

## License

[GPL-v3](LICENSE)
