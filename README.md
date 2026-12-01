# DraftDiff — Document Comparison Workbench

An NLP-assisted document comparison tool built with Flask, PyMuPDF, Scikit-learn, SentenceTransformers (`all-MiniLM-L6-v2`), python-docx, and ReportLab. Inspects exact/near-exact copied passages, aligned semantic units, directional containment, and inline word diffs across `.txt`, `.pdf`, and `.docx` drafts.

> **Disclaimer:** *Text overlap is not proof of unauthorized copying. Review the matched passages.*

---

## Key Capabilities

- **Unified Dual-Pane Workbench:** Drop `.txt`, `.pdf`, or `.docx` files or paste drafts directly into tall side-by-side panes with in-place review mode, synced scroll, `Prev` / `Next` match navigation (`Alt+Up` / `Alt+Down`), an **Only matches** toggle, and optional keyword highlighting (off by default).
- **High-Fidelity Extraction & Quality Warnings:** Uses PyMuPDF (`pymupdf`) with `NFKC` normalization, soft-hyphen repair, and bullet normalization while flagging scanned/empty PDF pages, custom-encoded glyphs, or broken word spacing.
- **Domain Profiles & Preprocessing:** Tailored **Essay / Prose**, **Resume / CV**, and **Source Code** profiles with configurable ignore rules (section headers, emails/phones/URLs/dates/numbers, quotes, references, questions, and custom template boilerplate), plus a `>= 8`-token minimum sentence filter in Essay mode.
- **Exact Spans & Aligned Semantics:** Combines deterministic `blake2b` k-shingling + Winnowing + local sequence alignment with 1-to-1 thresholded semantic unit matching (`linear_sum_assignment`), reporting **directional containment (`A → B`, `B → A`)**, **token coverage**, **similarity bands (`Low` / `Moderate` / `High`)**, **confidence**, per-signal contributions, `"why matched"` explanations, and word-level inline diffs.
- **Privacy & Ephemeral Retention:** Documents are analyzed on the server using in-memory `BytesIO` upload streams (`InMemoryRequest` capped at 10 MB / 25,000 words) and held only in a fixed 30-minute (`1800s`) monotonic-TTL in-memory store bound to your session cookie (`HttpOnly; SameSite=Lax`), never logged, with CSRF-protected **Delete Session Data** (`410 Gone` after deletion or expiry) and on-demand PDF streaming (`draftdiff_report.pdf`).

---

## Project Structure

```text
DraftDiff/
├── app.py                              # WSGI / CLI entrypoint
├── draftdiff/
│   ├── __init__.py                     # Flask create_app() + InMemoryRequest
│   ├── config.py                       # AppConfig loaded from environment (DRAFTDIFF_*)
│   ├── routes.py                       # /, /limits, /health, /check, /api/report/<id>, /export
│   ├── nlp/
│   │   ├── extractor.py                # PyMuPDF / DOCX / TXT extractors + quality scoring
│   │   ├── profiles.py                 # Essay / Resume / Code profiles + calibration loader
│   │   ├── preprocessor.py             # Entity masking, header detection, offset tokenization
│   │   ├── shingling.py                # Winnowing k-shingling, local alignment & word diffs
│   │   ├── analyzer.py                 # Calibrated comparison engine & semantic alignment
│   │   └── calibration.json            # Learned weights, thresholds & benchmark metrics
│   └── services/
│       ├── result_store.py             # Session-bound fixed-TTL store + background sweeper
│       └── pdf_report.py               # On-demand ReportLab PDF report generator
├── eval/
│   ├── dataset.jsonl                   # Deterministic synthetic/public-domain benchmark
│   ├── evaluate.py                     # Group-split evaluation metrics
│   ├── train_calibration.py            # GroupKFold LogisticRegression calibration trainer
│   └── metrics.json                    # Committed held-out benchmark report
├── templates/
│   ├── index.html
│   └── limits.html                     # Methodology, calibration & limits page
├── static/
│   ├── fonts/                          # Self-hosted Newsreader & IBM Plex Sans (.woff2)
│   ├── js/
│   │   ├── api.js
│   │   └── highlighter.js
│   ├── script.js
│   └── style.css
├── tests/
│   ├── conftest.py
│   ├── helpers.py
│   ├── test_analyzer.py
│   ├── test_api.py
│   ├── test_calibration_ci.py
│   └── test_contract.py
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Installation & Running

```bash
git clone <repository-url> DraftDiff
cd DraftDiff
pip install -r requirements.txt
# Development / testing tools:
pip install -r requirements-dev.txt
```

### Development
```bash
python app.py
# Or with auto-reload:
# $env:FLASK_DEBUG="1"; python app.py
```

### Production (Single-Worker Threaded WSGI)
Because `ResultStore` is in-memory, run a **single worker process with multiple threads** (not multiple independent worker processes unless backed by memory-only Redis):

```bash
waitress-serve --host=127.0.0.1 --port=5000 --threads=8 --max-request-body-size=10485760 --inbuf-overflow=10485760 app:app
```

*(Note: Setting `--inbuf-overflow` to match the 10 MB upload cap prevents Waitress from spooling incoming requests to temporary disk files; if deployed behind Nginx or a cloud proxy, disable request body disk buffering there as well.)*

Open **http://127.0.0.1:5000** in your browser (and `/limits` for methodology, calibration metrics, and blind spots).

---

## API Contract (`api_version: "2.0"`)

- `POST /check` (alias `/api/check`): Accepts multipart uploads (`file1`/`file2`), pasted text (`text1`/`text2`), or JSON, plus `profile` (`essay`/`resume`/`code`) and `ignore_rules`. Returns `report_id`, `expires_at_epoch`, `expires_in_seconds`, `band` (`low`/`moderate`/`high`), `confidence`, `disclaimer`, `containment`, `coverage`, `signals`, `spans` (with exact character offsets and `diff_ops`), and `extraction_warnings`.
  - *Deprecated legacy keys (`words1`, `words2`, `text1`, `text2`, `similarity`, `status`, `matched_sentences`, `analysis_id`, etc.) are preserved for backwards compatibility only and are subject to the same 30-minute TTL and deletion guarantees.*
- `GET /api/report/<report_id>`: Fetch active session report JSON (`410 Gone` after expiry/deletion, `403` across sessions).
- `DELETE /api/report/<report_id>`: Idempotently purge raw/extracted text and results (requires `X-CSRF-Token` matching `draftdiff_csrf` cookie).
- `GET /export/<report_id>`: Stream on-demand `draftdiff_report.pdf` (`410 Gone` after expiry/deletion).
- `GET /limits`: Methodology, benchmark metrics, and limitations page.
- `GET /health`: Service health & model status.

---

## Calibration Limits & Reproducibility

Calibration parameters in [calibration.json](file:///d:/OLD/DraftDiff/draftdiff/nlp/calibration.json) are learned via cross-validated `LogisticRegression` on a deterministic synthetic/public-domain benchmark ([eval/dataset.jsonl](file:///d:/OLD/DraftDiff/eval/dataset.jsonl)) split strictly by `source_group_id` so no source document leaks across train/val/test. **Calibrated bands reflect performance only on this benchmark** and do not guarantee precision or recall across external corpora, scanned documents lacking OCR, translated text, or domain-specific templates not excluded via Ignore Rules.

Re-run calibration & evaluation:
```bash
python -m eval.train_calibration
python -m eval.evaluate
```

---

## Testing & Linting

```bash
ruff check draftdiff tests eval app.py
pytest --cov=draftdiff --cov-report=term-missing
```

---

## Author

**Priyanshu Saini**  
GitHub: https://github.com/priyanshu-saini1
