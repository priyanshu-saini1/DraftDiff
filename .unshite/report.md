# UI Polish & QA Audit Report — DraftDiff

**URL tested:** `http://127.0.0.1:5055/` and `http://127.0.0.1:5055/limits` (Waitress WSGI server, offline HF hub mode)  
**Target aesthetic:** Warm paper editorial workbench (`#f5f2eb` paper, `#ffffff` cards, `#0c4a6e` deep slate-teal accent, **Newsreader** display headings + **IBM Plex Sans** UI/reading body).

---

## Automated Probe Summary (`v4`)

| Probe | Viewport / Route | Result | Findings |
| --- | --- | --- | --- |
| `slop-probe` | `1440×900` `/` (landing) | **100 / 100** (`Looks designed`) | `0` findings |
| `slop-probe` | `1440×900` `/` (results view) | **100 / 100** (`Looks designed`) | `0` findings |
| `qa-probe` | `1440×900` `/` (landing) | **PASS** | `0` issues |
| `qa-probe` | `390×844` `/` (landing) | **PASS** | `0` issues |
| `qa-probe` | `1440×900` `/` (results view) | **PASS** | `0` issues |
| `qa-probe` | `390×844` `/` (results view) | **PASS** | `0` issues |
| `qa-probe` | `1440×900` `/limits` | **PASS** | `0` issues |

**Runtime & Interaction Checks (`v4`):**
- Console errors: `0` · Page errors: `0` · Failed HTTP requests: `0`
- `Compare Documents` initially disabled: `true`, enabled after `Load Sample Pair`: `true`
- `Show keywords` unchecked by default: `true`
- TTL countdown badge rendered: `"Expires in 29:59"`
- Match navigation (`Next Match`): `"Match 1 of 3"` → `"Match 2 of 3"`
- `Only matches` toggle collapsed non-matching gap (`.skipped-divider` count: `1`)
- Two-click `Delete Session Data` triggered `#sessionGoneBanner` (`HTTP 410`) and disabled `Export PDF`: `true`
- `/limits` route HTTP status: `200`

---

## Issues Found & Fixed During Visual / Probe Audits

1. **CSS `[hidden]` Override Bug (spotted in `v2` screenshots):** Explicit `display: flex` rules on `.progress-banner`, `.review-toolbar`, `.file-chip-card`, `.pane-input-area`, and `.pane-preview-area` overrode the browser default `[hidden]` display behavior, leaving spinner banners, placeholder file chips, and raw textareas visible simultaneously. Fixed by adding `[hidden] { display: none !important; }` in [static/style.css](file:///d:/OLD/DraftDiff/static/style.css).
2. **Above-the-Fold Geometry & Mobile Nav Wrapping (fixed between `v2` → `v4`):**
   - Tightened hero, workbench, input pane (`244px` landing), preview scroll (`400px` desktop, `256px` mobile), and mobile topbar nav link spacing so landing, results, and `/limits` all fit cleanly at `1440×900` and `390×844` with zero `cut-by-fold` or `empty-screen` warnings.
   - Adjusted `.limits-main h1` to `clamp(2.15rem, 4.44vw, 4rem)` (`64px` at `1440px`) and compacted `.limits-card` padding so `/limits` displays both a primary display headline and all 4 methodology/calibration cards on one desktop viewport.
