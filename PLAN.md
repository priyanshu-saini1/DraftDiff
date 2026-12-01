# Document Comparison Workbench — P0 / P1 / P2 Roadmap

*(Supersedes the initial modularization plan, which is now implemented on `main`.)*

## Goal Description

Evolve the Flask workbench (`draftdiff/`, `templates/index.html`, `static/`) into an **honest, calibrated, domain-aware document comparison workbench** across three prioritized phases:

- **P0 (Trust & Correctness):** Reframe copy as a document comparison tool, correct `"locally"` to accurate server-processing language with a privacy/retention policy, upgrade PDF extraction (`pymupdf`) to fix spacing/hyphenation/bullets and emit quality warnings, preprocess entities (emails, phones, URLs, dates, numbers) and section headers with a `>= 8` token sentence filter, replace accusatory verdicts and naked single scores with overlap bands + disclaimer, and replace document mean-pooling with thresholded unit/chunk semantic alignment.
- **P1 (Real Detection Engine):** Add Winnowing k-shingling + gap-tolerant local alignment to extract exact copied spans (driving preview highlights), report directional containment (`A in B`, `B in A`) and token coverage instead of symmetric cosine/Jaccard, build a labeled evaluation dataset (`eval/`) to learn calibrated weights/thresholds and display confidence, and add `essay` / `resume` / `code` profiles plus configurable ignore rules.
- **P2 (Workbench UX & Polish):** Merge input and preview into tall synced-scroll dual panes with `Prev`/`Next` match navigation, an `"Only matches"` filter (and keyword highlighting off by default), loading/progress + validation states, real drag-and-drop zones, per-signal contribution bars with tooltips, `"why matched"` reasons + inline word diffs, secondary Export buttons, WCAG AA contrast verification, a footer + `/limits` transparency page, and a tightened, distinct editorial identity.

```mermaid
flowchart TD
    Upload["Unified Dual-Pane Dropzone / Editor"] -->|"POST /api/check + profile + ignore_rules"| Extract["PyMuPDF / DOCX / TXT Extractor + Quality Scorer"]
    Extract --> Preprocess["Preprocessor (Mask PII, Detect Headers, Profile Rules)"]
    Preprocess --> Exact["Winnowing Shingles + Local Span Alignment"]
    Preprocess --> Semantic["Chunked Unit Embeddings + Thresholded Alignment"]
    Exact --> Calibrate["Calibrated Scoring + Directional Containment + Confidence"]
    Semantic --> Calibrate
    Calibrate -->|"Typed Spans, Diffs, Warnings, Contributions"| Store["In-Memory Ephemeral ResultStore (TTL + Delete)"]
    Store -->|"JSON Response"| UI["Synced Scroll Workbench + Diff Inspector + Limits Page"]
    Store -->|"GET /api/export/<id>"| PDF["ReportLab Comparison Summary PDF"]
```

---

## Open Questions

1. **Product Branding:** Use **DraftDiff — Document Comparison Workbench** across the package, UI, reports, and documentation (`app.py` kept as WSGI entrypoint).
2. **Retention & Privacy Policy:** Keep ephemeral in-memory storage (`ResultStore`) with a **30-minute default TTL** (`1800s`), zero disk writes, and an explicit **"Delete Session Data"** button (`DELETE /api/report/<id>`).
3. **Evaluation & Calibration Source:** Build a self-contained deterministic labeled dataset (`eval/dataset.jsonl`) across `essay`, `resume`, and `code` pairs and persist learned weights/thresholds in `draftdiff/nlp/calibration.json`.
4. **Legacy Compatibility Fields:** Keep backward-compatible response keys alongside the new `containment`, `spans`, `signals`, `confidence`, and `extraction_warnings` payload.

---

## Proposed Changes

### Phase P0 — Trust, Correctness, Extraction & Aligned Semantics

#### [MODIFY] `requirements.txt` & `draftdiff/config.py`
- Add `PyMuPDF>=1.24,<2.0` and `scipy>=1.14,<2.0` to `requirements.txt`.
- Set `result_ttl_seconds = 1800`, `min_sentence_tokens = 8`, and calibrated `semantic_alignment_threshold` defaults in `draftdiff/config.py`.

#### [MODIFY] `draftdiff/nlp/extractor.py`
- Switch primary PDF extraction from `PyPDF2` to `pymupdf` (`import pymupdf`) with `NFKC` normalization, soft-hyphen repair (`word-\nwrap` → `wordwrap`), bullet normalization, and layout-aware spacing.
- Return `ExtractionOutput` with `page_count`, `words_extracted`, `quality` (`good` / `degraded` / `poor`), and user-visible `warnings` (possible scanned/empty pages, garbled `\ufffd`/PUA glyphs, missing/broken word spacing, or character truncation).

#### [NEW] `draftdiff/nlp/preprocessor.py`
- Mask or strip emails (`[EMAIL]`), URLs (`[URL]`), phone numbers (`[PHONE]`), dates (`[DATE]`), and standalone numbers (`[NUM]`) before vector/shingle matching while preserving exact display character offsets.
- Detect structural section headers (`is_header=True`) so boilerplate headings do not create false hits.
- Apply `min_sentence_tokens` (`>= 8` tokens for prose) to filter trivial short sentences.

#### [MODIFY] `draftdiff/nlp/analyzer.py`
- Replace document mean-pooling with **aligned chunk/sentence semantic matching**: encode coherent `>= 8`-token units (or ~80-token chunks) with `normalize_embeddings=True`, compute bipartite alignment via `scipy.optimize.linear_sum_assignment`, keep matches above calibrated threshold `tau`, and compute directional token-weighted semantic coverage.
- Replace accusatory verdict strings with neutral overlap bands (`Low` / `Moderate` / `High Overlap`) and a human-review disclaimer.

---

### Phase P1 — Real Detection: Winnowing, Alignment, Directional Containment, Calibration & Profiles

#### [NEW] `draftdiff/nlp/profiles.py`
- Implement `essay`, `resume`, and `code` profiles plus configurable `IgnoreRules` (`ignore_headers`, `ignore_quotes`, `ignore_references`, `ignore_questions`, `mask_entities`, and optional `template_text` boilerplate exclusion).

#### [NEW] `draftdiff/nlp/shingling.py`
- Implement token offset mapping, deterministic `blake2b` Winnowing `k`-shingling, and gap-tolerant local alignment returning `MatchedSpan(start1, end1, start2, end2, token_count, match_type, score, reason, diff_ops)` with `difflib.SequenceMatcher` word diffs.

#### [MODIFY] `draftdiff/nlp/analyzer.py`
- Compute directional containment (`containment_a_in_b`, `containment_b_in_a`), exact span coverage (`exact_coverage_a`, `exact_coverage_b`), semantic coverage (`semantic_coverage_a`, `semantic_coverage_b`), and `longest_exact_span_tokens`.
- Compute calibrated **Confidence** (`High` / `Medium` / `Low`) with explicit confidence reasons (length, extraction quality, signal agreement).
- Load learned parameters from `draftdiff/nlp/calibration.json`.

#### [NEW] `eval/dataset.jsonl`, `eval/train_calibration.py`, `eval/evaluate.py`, `draftdiff/nlp/calibration.json`
- Build labeled pairs (exact copy, partial containment, paraphrase, hard-negative same-topic pairs, resumes, code).
- Fit cross-validated weights & threshold via `scikit-learn` (`LogisticRegression` + grid-search F1 / ROC-AUC) and persist `calibration.json` + `eval/metrics.json`.

#### [MODIFY] `draftdiff/routes.py` & `draftdiff/services/pdf_report.py`
- Add `GET /limits` and `DELETE /api/report/<analysis_id>`.
- Accept `profile` and `ignore_rules` in `POST /check` and `POST /api/check`.
- Update ReportLab PDF export to report directional containment, signal contributions, extraction warnings, confidence, and the disclaimer.

---

### Phase P2 — Unified Dual-Pane Workbench, Synced Scroll, Diffs & Visual Identity

#### [MODIFY] `templates/index.html` & [NEW] `templates/limits.html`
- Tighten hero & spacing so the header, controls, and tall dual-pane workbench fit cleanly above the fold on `1440×900`.
- Merge upload/paste and preview into **two tall unified side-by-side panes** with an `Edit / Replace` toggle, real dropzones, and inline validation/loading/progress feedback.
- Add sticky comparison navigation (`Prev` / `Next` match, `Match X of Y`, `Sync Scroll`, `Only Matches`, `Show Keywords` off by default).
- Display directional containment cards, overlap band + confidence + disclaimer, signal contribution breakdown with tooltips, matched passages drawer with `"why matched"` reasons + inline `<del>`/`<ins>` word diffs, secondary Export buttons, privacy/retention statement, footer, and `/limits` page.

#### [MODIFY] `static/style.css`, `static/js/api.js`, `static/js/highlighter.js`, `static/script.js`
- Drive preview highlights directly from exact `(start, end)` span offsets (`exact`/`near_exact` vs `semantic`), support `"Only Matches"` paragraph collapsing, loop-guarded synced scrolling, `AbortController` loading state, accessible tooltips, and WCAG AA contrast across all states.

---

## Verification Plan

### Automated Tests
1. `ruff check draftdiff tests eval app.py`
2. `pytest --cov=draftdiff --cov-report=term-missing` (unit tests for PyMuPDF extraction quality, preprocessing/PII masking/header detection, `>= 8` token filter, winnowing/local alignment, directional containment, semantic alignment, profiles, ignore rules, `/limits`, `DELETE /api/report/<id>`)
3. `python -m eval.calibrate && python -m eval.evaluate` (verify calibrated metrics and low hard-negative false-positive rate)
4. Playwright E2E + `unshite-my-site` probes (`1440×900` and `390×844`) verifying unified panes, synced scroll, `Prev`/`Next`, `"Only matches"`, diffs, PDF export, `/limits`, and **100/100** score with **0** QA issues.

### Manual Verification
1. Start the server (`python app.py`), open `http://127.0.0.1:5000`, test a multi-page PDF with hyphenation/bullets, switch profiles (`Essay`, `Resume`, `Code`), step through matches with `Prev`/`Next`, inspect `"why matched"` + inline word diffs, and review `/limits` and `Delete Session Data`.
