"""Lazy-loading helper for spaCy models with automatic language detection.

Importing this module does *not* load any model; call ``get_nlp(text)`` or
``get_nlp_for_lang(lang)`` explicitly.

Language Detection
------------------
``detect_language(text)`` uses a lightweight, dependency-free heuristic:
if the proportion of CJK Unified Ideographs in the text exceeds a threshold
the text is classified as ``'zh'`` (Chinese); otherwise ``'en'`` (English).

Model Routing
-------------
- Chinese (``zh``) → ``zh_core_web_trf``
- English  (``en``) → ``en_core_web_trf``

Both pipelines are cached independently in a thread-safe manner so each is
loaded at most once per process lifetime.
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from spacy.language import Language

# ── Constants ─────────────────────────────────────────────────────────────────

ZH_MODEL = "zh_core_web_trf"
EN_MODEL = "en_core_web_trf"

#: Proportion of CJK characters above which text is classed as Chinese.
_CJK_THRESHOLD = 0.15

# ── Thread-safe per-language cache ────────────────────────────────────────────

_lock = threading.Lock()
_cache: dict[str, "Language"] = {}
_t2s_cache: dict[int, int] | None = None

Lang = Literal["zh", "en"]

_NON_ENTITY_NER_LABELS: frozenset[str] = frozenset(
    {"DATE", "TIME", "CARDINAL", "MONEY", "PERCENT", "QUANTITY", "ORDINAL"}
)
_UNIT_BOUNDARY_CHARS: frozenset[str] = frozenset({"年", "月", "日", "時", "分", "點", "元", "萬", "億"})


def _get_t2s_table() -> dict[int, int]:
    """Build a length-preserving 1-to-1 Traditional->Simplified character map."""
    global _t2s_cache
    if _t2s_cache is not None:
        return _t2s_cache
    try:
        import zhconv.zhconv as zhc  # type: ignore[import]

        d = zhc.getdict("zh-hans")
        _t2s_cache = {ord(k): ord(v) for k, v in d.items() if len(k) == 1 and len(v) == 1}
    except Exception:  # noqa: BLE001
        _t2s_cache = {}
    return _t2s_cache


def _repair_zh_token_boundaries(doc_s: "Any") -> tuple[list[str], list[bool]] | None:
    """Repair obvious Chinese segmentation boundary errors using doc_s's own detections.

    Returns ``(words, spaces)`` if any token boundary was repaired, else ``None``.
    """
    tokens = list(doc_s)
    if not tokens:
        return None

    # Known multi-character entity surfaces detected by NER in this document
    ent_surfaces = sorted(
        {
            ent.text.strip()
            for ent in getattr(doc_s, "ents", ())
            if ent.label_ in {"PERSON", "PER", "ORG", "GPE", "LOC", "FAC"} and len(ent.text.strip()) >= 2
        },
        key=len,
        reverse=True,
    )

    words: list[str] = []
    spaces: list[bool] = []
    changed = False
    i = 0

    while i < len(tokens):
        tok = tokens[i]
        text = tok.text
        has_ws = bool(tok.whitespace_)

        # Rule 1: Split numeral unit fused into following word (e.g. '18' + '日买进' -> '18日' + '买进')
        if (
            i > 0
            and (tokens[i - 1].pos_ == "NUM" or tokens[i - 1].like_num)
            and len(text) >= 2
            and text[0] in _UNIT_BOUNDARY_CHARS
            and not tokens[i - 1].whitespace_
        ):
            words.append(text[0])
            spaces.append(False)
            words.append(text[1:])
            spaces.append(has_ws)
            changed = True
            i += 1
            continue

        # Rule 2: Repair known entity split across 2..4 adjacent non-whitespace tokens
        # (e.g. '谢典' + '霖涉' -> '谢典霖' + '涉', or '南鲲' + '鯓' + '代天府' -> '南鲲鯓代天府')
        if i + 1 < len(tokens) and not has_ws:
            matched_merge: tuple[int, int, int, str] | None = None
            for span_len in range(min(4, len(tokens) - i), 1, -1):
                window = tokens[i : i + span_len]
                if any(bool(t.whitespace_) for t in window[:-1]):
                    continue
                combined = "".join(t.text for t in window)
                for es in ent_surfaces:
                    if es in combined and all(t.text != es for t in window):
                        idx = combined.find(es)
                        # Confirm the entity actually bridges across multiple tokens in the window
                        first_len = len(window[0].text)
                        last_start = len(combined) - len(window[-1].text)
                        if idx < first_len and idx + len(es) > last_start:
                            matched_merge = (
                                span_len,
                                idx,
                                idx + len(es),
                                combined,
                            )
                            break
                if matched_merge is not None:
                    break

            if matched_merge is not None:
                span_len, start, end, combined = matched_merge
                tail_ws = bool(tokens[i + span_len - 1].whitespace_)
                if start > 0:
                    words.append(combined[:start])
                    spaces.append(False)
                words.append(combined[start:end])
                spaces.append(False if end < len(combined) else tail_ws)
                if end < len(combined):
                    words.append(combined[end:])
                    spaces.append(tail_ws)
                changed = True
                i += span_len
                continue

        words.append(text)
        spaces.append(has_ws)
        i += 1

    return (words, spaces) if changed else None


def _run_pipeline_on_tokens(raw_nlp: "Language", words: list[str], spaces: list[bool]) -> "Any":
    """Run all post-tokenizer pipeline components on custom-repaired tokens."""
    from spacy.tokens import Doc

    doc = Doc(raw_nlp.vocab, words=words, spaces=spaces)
    for _name, proc in raw_nlp.pipeline:
        doc = proc(doc)
    return doc


def _restore_traditional_doc(raw_nlp: "Language", doc_s: "Any", orig_text: str) -> "Any":
    """Map Simplified-parsed Doc back onto original Traditional Chinese character offsets."""
    from spacy.tokens import Doc, Span

    tokens_s = list(doc_s)
    words_t: list[str] = []
    spaces_t: list[bool] = []
    offset = 0

    for tok in tokens_s:
        if tok.text and not tok.text[0].isspace():
            while offset < len(orig_text) and orig_text[offset].isspace():
                offset += 1
        tlen = len(tok.text)
        orig_slice = orig_text[offset : offset + tlen]
        words_t.append(orig_slice if len(orig_slice) == tlen else tok.text)
        ws_len = len(tok.whitespace_)
        spaces_t.append(bool(ws_len))
        offset += tlen + ws_len

    doc_t = Doc(raw_nlp.vocab, words=words_t, spaces=spaces_t)

    # Restore sentence boundaries first
    for idx, tok_s in enumerate(tokens_s):
        if idx == 0:
            doc_t[idx].is_sent_start = True
        elif tok_s.is_sent_start is not None:
            doc_t[idx].is_sent_start = bool(tok_s.is_sent_start)

    # Restore POS, tags, dependency heads/labels, and lemmas
    for idx, tok_s in enumerate(tokens_s):
        tok_t = doc_t[idx]
        tok_t.pos = tok_s.pos
        tok_t.tag = tok_s.tag
        tok_t.dep = tok_s.dep
        tok_t.head = doc_t[tok_s.head.i]
        if tok_s.lemma_ == tok_s.text or not tok_s.lemma:
            tok_t.lemma_ = words_t[idx]
        else:
            tok_t.lemma = tok_s.lemma

    # Restore NER spans safely
    spans_t: list[Span] = []
    for ent in getattr(doc_s, "ents", ()):
        spans_t.append(Span(doc_t, ent.start, ent.end, label=ent.label))
    if spans_t:
        doc_t.ents = spans_t

    return doc_t


class _TraditionalZhPipeline:
    """Drop-in spaCy Language wrapper that parses Traditional Chinese via 1-to-1 Simplified alignment."""

    def __init__(self, raw_nlp: "Language") -> None:
        self._nlp = raw_nlp
        self._t2s = _get_t2s_table()

    def __getattr__(self, name: str):
        return getattr(self._nlp, name)

    def __call__(self, text: str) -> "Any":
        if not self._t2s:
            return self._nlp(text)

        simp_text = text.translate(self._t2s)
        doc_s = self._nlp(simp_text)

        repaired = _repair_zh_token_boundaries(doc_s)
        if repaired is not None:
            words, spaces = repaired
            doc_s = _run_pipeline_on_tokens(self._nlp, words, spaces)

        return _restore_traditional_doc(self._nlp, doc_s, text)

    def pipe(self, texts, batch_size: int = 16):
        if not self._t2s:
            yield from self._nlp.pipe(texts, batch_size=batch_size)
            return

        orig_list = list(texts)
        simp_list = [t.translate(self._t2s) for t in orig_list]
        for orig_text, doc_s in zip(orig_list, self._nlp.pipe(simp_list, batch_size=batch_size)):
            repaired = _repair_zh_token_boundaries(doc_s)
            if repaired is not None:
                words, spaces = repaired
                doc_s = _run_pipeline_on_tokens(self._nlp, words, spaces)
            yield _restore_traditional_doc(self._nlp, doc_s, orig_text)

# ── Public API ────────────────────────────────────────────────────────────────


def detect_language(text: str) -> Lang:
    """Return ``'zh'`` if *text* is predominantly Chinese, else ``'en'``.

    The detection is purely character-level — no external library required.
    CJK Unified Ideographs (U+4E00–U+9FFF) and common CJK extensions are
    counted; if they make up more than ``_CJK_THRESHOLD`` of all alphabetic
    characters the text is treated as Chinese.

    Parameters
    ----------
    text:
        Raw input string (may be any length; empty string returns ``'zh'``
        as a safe default because the original package only handled Chinese).

    Returns
    -------
    ``'zh'`` or ``'en'``
    """
    if not text:
        return "zh"

    cjk_count = 0
    alpha_count = 0

    for ch in text:
        cp = ord(ch)
        # CJK Unified Ideographs (U+4E00–U+9FFF) + common extensions
        if (
            (0x4E00 <= cp <= 0x9FFF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0x20000 <= cp <= 0x2A6DF)
        ):
            cjk_count += 1
            alpha_count += 1
        elif ch.isalpha():
            alpha_count += 1

    if alpha_count == 0:
        return "zh"

    return "zh" if (cjk_count / alpha_count) >= _CJK_THRESHOLD else "en"


def get_nlp_model(model_name: str = "zh_core_web_trf") -> "Language":
    """Return a loaded spaCy model, auto-downloading it when not yet installed.

    This is the **unified entry point** for obtaining any spaCy model.  It
    checks whether *model_name* is already installed in the current environment
    and, if not, downloads it automatically before loading.  All callers
    throughout the package should use this function instead of calling
    ``spacy.load()`` directly.

    Parameters
    ----------
    model_name:
        The spaCy model package name (e.g. ``"zh_core_web_trf"`` or
        ``"en_core_web_trf"``).  Defaults to ``"zh_core_web_trf"``.

    Returns
    -------
    A loaded ``spacy.Language`` instance.

    Raises
    ------
    RuntimeError
        When spaCy is not installed, or when the model cannot be downloaded
        (e.g. no network access or insufficient permissions).
    """
    try:
        import spacy  # lazy import – spacy not required at module load time

        if not spacy.util.is_package(model_name):
            print(f"Downloading language model '{model_name}'...")
            try:
                spacy.cli.download(model_name)
            except SystemExit as exc:
                # spacy.cli.download calls sys.exit(0) on success in some versions
                if exc.code not in (None, 0):
                    raise RuntimeError(
                        f"Failed to auto-download spaCy model '{model_name}' (exit code {exc.code})."
                    ) from exc
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Failed to auto-download spaCy model '{model_name}'.\n"
                    "Please check your network connection and package permissions, "
                    "or install manually:\n\n"
                    f"    python -m spacy download {model_name}\n"
                ) from exc

        return spacy.load(model_name)

    except ImportError as exc:
        raise RuntimeError(
            "spaCy is not installed. Install it with:\n\n"
            "    pip install spacy\n"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' could not be loaded after download.\n"
            "Try installing it manually:\n\n"
            f"    python -m spacy download {model_name}\n"
        ) from exc


def get_nlp_for_lang(lang: Lang) -> "Language":
    """Return a cached spaCy pipeline for *lang* (``'zh'`` or ``'en'``).

    The pipeline is loaded at most once and then reused.  Thread-safe via
    double-checked locking.  Model installation is handled automatically by
    :func:`get_nlp_model` — no manual ``python -m spacy download`` step
    is required.

    Raises
    ------
    RuntimeError
        When the required spaCy model cannot be loaded or downloaded, with a
        clear instruction on how to fix it manually.
    """
    if lang in _cache:
        return _cache[lang]

    with _lock:
        if lang in _cache:
            return _cache[lang]

        model_name = ZH_MODEL if lang == "zh" else EN_MODEL
        try:
            from spacy.language import Language

            try:
                @Language.component("news_deframe_sentencizer")
                def _custom_sentence_boundaries(doc):
                    for i, token in enumerate(doc[:-1]):
                        if token.text in {"。", "！", "？", "!", "?", "…"} or "\n" in token.text_with_ws:
                            doc[i + 1].is_sent_start = True
                    return doc
            except ValueError:
                pass

            loaded = get_nlp_model(model_name)
            if "news_deframe_sentencizer" not in loaded.pipe_names:
                # zh_core_web_trf has no 'parser'; insert before 'senter' if
                # available, otherwise append to the end of the pipeline.
                if "parser" in loaded.pipe_names:
                    loaded.add_pipe("news_deframe_sentencizer", before="parser")
                elif "senter" in loaded.pipe_names:
                    loaded.add_pipe("news_deframe_sentencizer", before="senter")
                else:
                    loaded.add_pipe("news_deframe_sentencizer", last=True)
            _cache[lang] = _TraditionalZhPipeline(loaded) if lang == "zh" else loaded
        except ImportError as exc:
            raise RuntimeError(
                "spaCy is not installed. Install it with:\n\n"
                "    pip install spacy\n"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed.\n"
                "Install it with:\n\n"
                f"    python -m spacy download {model_name}\n"
            ) from exc

    return _cache[lang]


def get_nlp(text: str = "") -> "Language":
    """Return the correct spaCy pipeline for *text*, auto-detecting language.

    This is the primary entry point for callers that already have the raw
    text available.  Pass an empty string to get the Chinese pipeline (the
    original backwards-compatible default).

    Parameters
    ----------
    text:
        The article text used for language detection.  If omitted the
        Chinese pipeline is returned.

    Returns
    -------
    A cached ``spacy.Language`` instance.
    """
    lang = detect_language(text)
    return get_nlp_for_lang(lang)

