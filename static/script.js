import { compareDocuments, deleteReport, exportJsonUrl, exportPdfUrl } from "./js/api.js";
import { focusSpanInPanes, renderDocumentPreview } from "./js/highlighter.js";

const MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED_EXTS = [".txt", ".pdf", ".docx"];

const SAMPLE_A = [
    "Vector space models transform unstructured text into numerical feature vectors for automated comparison.",
    "Term frequency inverse document frequency downweights frequent words while emphasizing distinctive topical terms across collections.",
    "",
    "Dedicated bus rapid transit corridors improve weekday commuter reliability by separating coaches from congested mixed traffic.",
    "Off-board fare collection at elevated platforms reduces boarding dwell times significantly during morning rush hours.",
].join("\n");

const SAMPLE_B = [
    "Modern digital libraries index millions of technical articles for fast search and duplicate review.",
    "",
    "Term frequency inverse document frequency downweights frequent words while emphasizing distinctive topical terms across collections.",
    "",
    "Dedicated rapid transit bus lanes keep city coaches out of heavy rush-hour traffic so daily riders stay on schedule.",
    "Collecting fares on raised stations before passengers board cuts morning stop delays.",
].join("\n");

const state = {
    files: { 1: null, 2: null },
    mode: { 1: "input", 2: "input" },
    lastResult: null,
    activeSpanIndex: -1,
    countdownTimer: null,
    abortController: null,
    expiredOrDeleted: false,
    scrollSyncLock: false,
};

function getCsrfToken() {
    const cookieMatch = document.cookie.match(/(?:^|;\s*)draftdiff_csrf=([^;]+)/);
    if (cookieMatch) {
        return decodeURIComponent(cookieMatch[1]);
    }
    return document.querySelector('meta[name="csrf-token"]')?.getAttribute("content") || "";
}

function countWords(text) {
    const trimmed = (text || "").trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
}

function hasAllowedExt(filename) {
    const lower = (filename || "").toLowerCase();
    return ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
}

function showValidation(message) {
    const banner = document.getElementById("validationBanner");
    if (!message) {
        banner.hidden = true;
        banner.textContent = "";
        return;
    }
    banner.textContent = message;
    banner.hidden = false;
}

function updatePaneMeta(side) {
    const file = state.files[side];
    const textVal = document.getElementById(`text${side}`).value;
    const metaEl = document.getElementById(`paneMeta${side}`);
    const titleEl = document.getElementById(`paneTitle${side}`);

    if (file) {
        const kb = Math.max(1, Math.round(file.size / 1024));
        titleEl.textContent = file.name;
        metaEl.textContent = `${kb} KB · Ready to compare`;
    } else {
        const words = countWords(textVal);
        titleEl.textContent = side === 1 ? "Document A (Source)" : "Document B (Comparison)";
        metaEl.textContent = words ? `${words} words · Pasted draft` : "0 words · Drop file or paste text";
    }
}

function updateCompareButtonState() {
    const hasSide1 = Boolean(state.files[1] || document.getElementById("text1").value.trim());
    const hasSide2 = Boolean(state.files[2] || document.getElementById("text2").value.trim());
    document.getElementById("compareBtn").disabled = !(hasSide1 && hasSide2);
}

function setPaneMode(side, mode) {
    state.mode[side] = mode;
    const inputWrap = document.getElementById(`inputWrap${side}`);
    const previewWrap = document.getElementById(`previewWrap${side}`);
    const editBtn = document.getElementById(`editBtn${side}`);
    const browseBtn = document.getElementById(`browseBtn${side}`);

    const isPreview = mode === "preview";
    inputWrap.hidden = isPreview;
    previewWrap.hidden = !isPreview;
    editBtn.hidden = !isPreview;
    browseBtn.hidden = isPreview;
}

function setPaneFile(side, file) {
    showValidation("");
    if (!file) {
        state.files[side] = null;
        document.getElementById(`fileCard${side}`).hidden = true;
        document.getElementById(`text${side}`).hidden = false;
        document.getElementById(`file${side}`).value = "";
        updatePaneMeta(side);
        updateCompareButtonState();
        return;
    }

    if (!hasAllowedExt(file.name)) {
        showValidation(`Unsupported file '${file.name}'. Allowed types: .txt, .pdf, .docx.`);
        return;
    }
    if (file.size > MAX_BYTES) {
        showValidation(`File '${file.name}' exceeds the 10 MB upload limit.`);
        return;
    }

    state.files[side] = file;
    document.getElementById(`fileChipName${side}`).textContent = file.name;
    document.getElementById(`fileChipSize${side}`).textContent = `${Math.max(1, Math.round(file.size / 1024))} KB`;
    document.getElementById(`fileCard${side}`).hidden = false;
    document.getElementById(`text${side}`).hidden = true;
    setPaneMode(side, "input");
    updatePaneMeta(side);
    updateCompareButtonState();
}

function renderExtractionWarnings(warningsObj) {
    for (const [side, key] of [
        [1, "doc1"],
        [2, "doc2"],
    ]) {
        const banner = document.getElementById(`warningBanner${side}`);
        const list = warningsObj?.[key] || [];
        if (!list.length) {
            banner.hidden = true;
            banner.textContent = "";
            continue;
        }
        banner.textContent = `Extraction notice: ${list.join(" ")}`;
        banner.hidden = false;
    }
}

function refreshPreviews() {
    if (!state.lastResult) {
        return;
    }
    const onlyMatches = document.getElementById("onlyMatchesToggle").checked;
    const showKeywords = document.getElementById("showKeywordsToggle").checked;

    renderDocumentPreview(
        document.getElementById("previewContent1"),
        state.lastResult.text1,
        state.lastResult.spans,
        state.lastResult.common_words,
        1,
        { onlyMatches, showKeywords }
    );
    renderDocumentPreview(
        document.getElementById("previewContent2"),
        state.lastResult.text2,
        state.lastResult.spans,
        state.lastResult.common_words,
        2,
        { onlyMatches, showKeywords }
    );

    if (state.activeSpanIndex >= 0 && state.lastResult.spans[state.activeSpanIndex]) {
        focusSpanInPanes(state.lastResult.spans[state.activeSpanIndex].id);
    }
}

function selectMatch(index) {
    const spans = state.lastResult?.spans || [];
    const counterEl = document.getElementById("matchCounter");
    const prevBtn = document.getElementById("prevMatchBtn");
    const nextBtn = document.getElementById("nextMatchBtn");

    if (!spans.length) {
        state.activeSpanIndex = -1;
        counterEl.textContent = "0 matches";
        prevBtn.disabled = true;
        nextBtn.disabled = true;
        return;
    }

    const bounded = ((index % spans.length) + spans.length) % spans.length;
    state.activeSpanIndex = bounded;
    counterEl.textContent = `Match ${bounded + 1} of ${spans.length}`;
    prevBtn.disabled = spans.length <= 1;
    nextBtn.disabled = spans.length <= 1;

    focusSpanInPanes(spans[bounded].id);
    document.querySelectorAll(".pair-card").forEach((card, idx) => {
        card.classList.toggle("is-active", idx === bounded);
    });
}

function stopCountdown() {
    if (state.countdownTimer) {
        clearInterval(state.countdownTimer);
        state.countdownTimer = null;
    }
}

function markSessionGone(reasonText) {
    stopCountdown();
    state.expiredOrDeleted = true;

    const timerEl = document.getElementById("ttlCountdown");
    if (timerEl) {
        timerEl.textContent = "Expired (00:00)";
        timerEl.classList.add("is-expired");
    }
    const exportPdf = document.getElementById("exportPdfBtn");
    const exportJson = document.getElementById("exportJsonBtn");
    const delBtn = document.getElementById("deleteSessionBtn");
    if (exportPdf) exportPdf.disabled = true;
    if (exportJson) exportJson.disabled = true;
    if (delBtn) delBtn.disabled = true;

    const goneBanner = document.getElementById("sessionGoneBanner");
    if (goneBanner) {
        goneBanner.textContent = reasonText;
        goneBanner.hidden = false;
    }
}

function startCountdown(expiresAtEpoch) {
    stopCountdown();
    state.expiredOrDeleted = false;

    const tick = () => {
        const timerEl = document.getElementById("ttlCountdown");
        if (!timerEl) {
            return;
        }
        const remaining = Math.max(0, Math.floor(expiresAtEpoch - Date.now() / 1000));
        const mins = String(Math.floor(remaining / 60)).padStart(2, "0");
        const secs = String(remaining % 60).padStart(2, "0");
        timerEl.textContent = `Expires in ${mins}:${secs}`;
        if (remaining <= 0) {
            markSessionGone(
                "This comparison report has expired (HTTP 410 Gone) and was purged from server memory. Run Compare Documents to create a new session."
            );
        }
    };

    tick();
    state.countdownTimer = setInterval(tick, 1000);
}

function buildDiffElement(diffOps) {
    const wrap = document.createElement("div");
    wrap.className = "pair-diff";
    for (const part of diffOps || []) {
        if (!part.text) {
            continue;
        }
        if (part.op === "delete") {
            const del = document.createElement("del");
            del.className = "diff-del";
            del.textContent = part.text;
            wrap.appendChild(del);
        } else if (part.op === "insert") {
            const ins = document.createElement("ins");
            ins.className = "diff-ins";
            ins.textContent = part.text;
            wrap.appendChild(ins);
        } else {
            wrap.appendChild(document.createTextNode(part.text));
        }
        wrap.appendChild(document.createTextNode(" "));
    }
    return wrap;
}

function renderResults(data) {
    const container = document.getElementById("resultsBody");
    container.className = "results-card";

    // Header row: band + confidence + TTL countdown + actions
    const topBar = document.createElement("div");
    topBar.className = "results-header";

    const badges = document.createElement("div");
    badges.className = "band-group";
    const h2 = document.createElement("h2");
    h2.textContent = "Comparison Summary";
    const bandPill = document.createElement("span");
    bandPill.className = `band-pill band-${data.band}`;
    bandPill.textContent = data.band_label;
    const confPill = document.createElement("span");
    confPill.className = `conf-pill conf-${data.confidence.level}`;
    confPill.textContent = `Confidence: ${data.confidence.level.toUpperCase()}`;
    confPill.title = (data.confidence.reasons || []).join(" ");
    badges.append(h2, bandPill, confPill);

    const actions = document.createElement("div");
    actions.className = "result-actions";

    const ttlBadge = document.createElement("span");
    ttlBadge.id = "ttlCountdown";
    ttlBadge.className = "ttl-badge";
    ttlBadge.textContent = "Expires in 30:00";

    const exportPdfBtn = document.createElement("button");
    exportPdfBtn.type = "button";
    exportPdfBtn.id = "exportPdfBtn";
    exportPdfBtn.className = "secondary-btn";
    exportPdfBtn.textContent = "Export PDF";
    exportPdfBtn.addEventListener("click", async () => {
        const res = await fetch(exportPdfUrl(data.report_id));
        if (res.status === 410) {
            markSessionGone("Report expired or deleted (410 Gone). Export is unavailable.");
            return;
        }
        if (res.ok) {
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "draftdiff_report.pdf";
            a.click();
            URL.revokeObjectURL(url);
        }
    });

    const exportJsonBtn = document.createElement("button");
    exportJsonBtn.type = "button";
    exportJsonBtn.id = "exportJsonBtn";
    exportJsonBtn.className = "ghost-btn";
    exportJsonBtn.textContent = "Export JSON";
    exportJsonBtn.addEventListener("click", async () => {
        const res = await fetch(exportJsonUrl(data.report_id));
        if (res.status === 410) {
            markSessionGone("Report expired or deleted (410 Gone). Export is unavailable.");
            return;
        }
        if (res.ok) {
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `draftdiff_${data.report_id.slice(0, 8)}.json`;
            a.click();
            URL.revokeObjectURL(url);
        }
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.id = "deleteSessionBtn";
    deleteBtn.className = "danger-ghost-btn";
    deleteBtn.textContent = "Delete Session Data";
    deleteBtn.dataset.armed = "false";
    deleteBtn.addEventListener("click", async () => {
        if (deleteBtn.dataset.armed !== "true") {
            deleteBtn.dataset.armed = "true";
            deleteBtn.textContent = "Confirm Delete?";
            setTimeout(() => {
                if (deleteBtn.dataset.armed === "true" && !deleteBtn.disabled) {
                    deleteBtn.dataset.armed = "false";
                    deleteBtn.textContent = "Delete Session Data";
                }
            }, 4000);
            return;
        }
        try {
            await deleteReport(data.report_id, getCsrfToken());
            markSessionGone(
                "Session data deleted immediately from server memory (410 Gone). Export is disabled."
            );
        } catch (err) {
            showValidation(err.message);
        }
    });

    actions.append(ttlBadge, exportPdfBtn, exportJsonBtn, deleteBtn);
    topBar.append(badges, actions);

    // Session gone / expiry notice (hidden until deleted/expired)
    const goneBanner = document.createElement("div");
    goneBanner.id = "sessionGoneBanner";
    goneBanner.className = "inline-alert";
    goneBanner.hidden = true;

    // Required disclaimer + confidence rationale
    const disclaimerBox = document.createElement("div");
    disclaimerBox.className = "disclaimer-banner";
    const discStrong = document.createElement("strong");
    discStrong.textContent = data.disclaimer;
    const confNote = document.createElement("span");
    confNote.className = "conf-reasons";
    confNote.textContent = ` ${(data.confidence.reasons || []).join(" ")}`;
    disclaimerBox.append(discStrong, confNote);

    // Directional Containment & Coverage Strip
    const containmentGrid = document.createElement("div");
    containmentGrid.className = "containment-grid";

    const buildMetricCard = (title, value, sub) => {
        const card = document.createElement("div");
        card.className = "containment-card";
        const lbl = document.createElement("span");
        lbl.className = "metric-label";
        lbl.textContent = title;
        const val = document.createElement("strong");
        val.className = "metric-value";
        val.textContent = value;
        const det = document.createElement("span");
        det.className = "metric-sub";
        det.textContent = sub;
        card.append(lbl, val, det);
        return card;
    };

    containmentGrid.append(
        buildMetricCard(
            "Doc A contained in Doc B",
            `${data.containment.a_in_b}%`,
            `Exact spans: ${data.coverage.exact_a}% · Semantic: ${data.coverage.semantic_a}%`
        ),
        buildMetricCard(
            "Doc B contained in Doc A",
            `${data.containment.b_in_a}%`,
            `Exact spans: ${data.coverage.exact_b}% · Semantic: ${data.coverage.semantic_b}%`
        ),
        buildMetricCard(
            "Aligned passages",
            String(data.coverage.matched_span_count),
            `Longest contiguous run: ${data.coverage.longest_exact_tokens} tokens`
        ),
        buildMetricCard(
            "Comparable tokens",
            `${data.summary1.tokens} vs ${data.summary2.tokens}`,
            `Masked entities: ${data.summary1.entities_masked + data.summary2.entities_masked} · Headers: ${data.summary1.headers_detected + data.summary2.headers_detected}`
        )
    );

    // Signal Contribution Bars with tooltips
    const signalSec = document.createElement("div");
    signalSec.className = "signals-section";
    const sigTitle = document.createElement("h3");
    sigTitle.className = "sub-heading";
    sigTitle.textContent = "Signal Contributions (Calibrated)";
    const sigGrid = document.createElement("div");
    sigGrid.className = "signals-grid";

    for (const sig of data.signals || []) {
        const card = document.createElement("div");
        card.className = "signal-card";

        const head = document.createElement("div");
        head.className = "signal-head";
        const nameSpan = document.createElement("span");
        nameSpan.textContent = sig.label;
        const tipBtn = document.createElement("button");
        tipBtn.type = "button";
        tipBtn.className = "tip-btn";
        tipBtn.textContent = "?";
        tipBtn.title = sig.tooltip;
        tipBtn.setAttribute("aria-label", sig.tooltip);
        head.append(nameSpan, tipBtn);

        const numbers = document.createElement("div");
        numbers.className = "signal-nums";
        numbers.textContent = `${sig.raw_score}% × ${sig.weight}% = +${sig.contribution} pts`;

        const track = document.createElement("div");
        track.className = "mini-track";
        const fill = document.createElement("div");
        fill.className = "mini-fill";
        fill.style.width = `${Math.min(100, Math.max(0, sig.raw_score))}%`;
        track.appendChild(fill);

        card.append(head, numbers, track);
        sigGrid.appendChild(card);
    }
    signalSec.append(sigTitle, sigGrid);

    // Matched Passages + Inline Diffs
    const pairsSec = document.createElement("div");
    pairsSec.className = "pairs-section";
    const pairsHeading = document.createElement("h3");
    pairsHeading.className = "sub-heading";
    pairsHeading.textContent = `Matched Passages (${data.spans.length})`;
    pairsSec.appendChild(pairsHeading);

    if (data.spans.length) {
        const list = document.createElement("div");
        list.className = "pairs-list";
        data.spans.forEach((sp, idx) => {
            const card = document.createElement("button");
            card.type = "button";
            card.className = "pair-card";
            card.addEventListener("click", () => selectMatch(idx));

            const meta = document.createElement("div");
            meta.className = "pair-meta";
            const typeTag = document.createElement("span");
            typeTag.className = `type-tag type-${sp.match_type}`;
            typeTag.textContent =
                sp.match_type === "exact"
                    ? "Exact"
                    : sp.match_type === "near_exact"
                      ? "Near-Exact"
                      : "Semantic";
            const scoreSpan = document.createElement("span");
            scoreSpan.className = "pair-score";
            scoreSpan.textContent = `${sp.score}%`;
            const reasonSpan = document.createElement("span");
            reasonSpan.className = "pair-reason";
            reasonSpan.textContent = sp.reason;
            meta.append(typeTag, scoreSpan, reasonSpan);

            card.append(meta, buildDiffElement(sp.diff_ops));
            list.appendChild(card);
        });
        pairsSec.appendChild(list);
    } else {
        const none = document.createElement("p");
        none.className = "pairs-none";
        none.textContent = "No contiguous spans or semantic units met the match thresholds.";
        pairsSec.appendChild(none);
    }

    container.replaceChildren(
        topBar,
        goneBanner,
        disclaimerBox,
        containmentGrid,
        signalSec,
        pairsSec
    );

    startCountdown(data.expires_at_epoch);
}

async function handleCompare() {
    showValidation("");
    const formData = new FormData();

    for (const side of [1, 2]) {
        const file = state.files[side];
        const pasted = document.getElementById(`text${side}`).value.trim();
        if (file) {
            formData.append(`file${side}`, file);
        } else if (pasted) {
            formData.append(`text${side}`, pasted);
            formData.append(`name${side}`, side === 1 ? "Document A (Pasted)" : "Document B (Pasted)");
        } else {
            showValidation(`Provide a file or pasted text for Document ${side === 1 ? "A" : "B"}.`);
            return;
        }
    }

    const profile = document.getElementById("profileSelect").value;
    formData.append("profile", profile);
    formData.append("ignore_headers", document.getElementById("ruleHeaders").checked ? "true" : "false");
    formData.append("mask_entities", document.getElementById("ruleEntities").checked ? "true" : "false");
    formData.append("ignore_quotes", document.getElementById("ruleQuotes").checked ? "true" : "false");
    formData.append("ignore_references", document.getElementById("ruleReferences").checked ? "true" : "false");
    formData.append("ignore_questions", document.getElementById("ruleQuestions").checked ? "true" : "false");
    formData.append("template_text", document.getElementById("templateText").value || "");

    const compareBtn = document.getElementById("compareBtn");
    const cancelBtn = document.getElementById("cancelBtn");
    const progressWrap = document.getElementById("progressBarWrap");
    const progressText = document.getElementById("progressStatus");

    state.abortController = new AbortController();
    compareBtn.disabled = true;
    cancelBtn.hidden = false;
    progressWrap.hidden = false;
    progressText.textContent = "Extracting & preprocessing documents…";

    const stageTimer = setTimeout(() => {
        progressText.textContent = "Aligning shingled spans & semantic units on server…";
    }, 650);

    try {
        const data = await compareDocuments(formData, state.abortController.signal);
        state.lastResult = data;

        document.getElementById("paneTitle1").textContent = data.file1_name;
        document.getElementById("paneTitle2").textContent = data.file2_name;
        document.getElementById("paneMeta1").textContent = `${data.summary1.tokens} comparable tokens · ${data.summary1.words} words`;
        document.getElementById("paneMeta2").textContent = `${data.summary2.tokens} comparable tokens · ${data.summary2.words} words`;

        renderExtractionWarnings(data.extraction_warnings);
        setPaneMode(1, "preview");
        setPaneMode(2, "preview");
        document.getElementById("reviewToolbar").hidden = false;

        refreshPreviews();
        renderResults(data);
        selectMatch(0);
    } catch (err) {
        if (err.name === "AbortError") {
            showValidation("Comparison canceled.");
        } else {
            showValidation(err.message || "Comparison failed.");
        }
    } finally {
        clearTimeout(stageTimer);
        progressWrap.hidden = true;
        cancelBtn.hidden = true;
        state.abortController = null;
        updateCompareButtonState();
    }
}

function setupSyncedScroll() {
    const p1 = document.getElementById("previewContent1");
    const p2 = document.getElementById("previewContent2");
    const syncScroll = (src, dst) => {
        if (state.scrollSyncLock || !document.getElementById("syncScrollToggle").checked) {
            return;
        }
        const maxSrc = src.scrollHeight - src.clientHeight;
        const maxDst = dst.scrollHeight - dst.clientHeight;
        if (maxSrc <= 0 || maxDst <= 0) {
            return;
        }
        state.scrollSyncLock = true;
        dst.scrollTop = (src.scrollTop / maxSrc) * maxDst;
        requestAnimationFrame(() => {
            state.scrollSyncLock = false;
        });
    };
    p1.addEventListener("scroll", () => syncScroll(p1, p2));
    p2.addEventListener("scroll", () => syncScroll(p2, p1));
}

function setupDropzones() {
    for (const side of [1, 2]) {
        const input = document.getElementById(`file${side}`);
        const browseBtn = document.getElementById(`browseBtn${side}`);
        const editBtn = document.getElementById(`editBtn${side}`);
        const clearBtn = document.getElementById(`clearFile${side}`);
        const textarea = document.getElementById(`text${side}`);
        const dropzone = document.getElementById(`inputWrap${side}`);

        browseBtn.addEventListener("click", () => input.click());
        input.addEventListener("change", () => setPaneFile(side, input.files[0] || null));
        clearBtn.addEventListener("click", () => setPaneFile(side, null));
        editBtn.addEventListener("click", () => setPaneMode(side, "input"));

        textarea.addEventListener("input", () => {
            showValidation("");
            updatePaneMeta(side);
            updateCompareButtonState();
        });

        dropzone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropzone.classList.add("is-dragover");
        });
        dropzone.addEventListener("dragleave", () => {
            dropzone.classList.remove("is-dragover");
        });
        dropzone.addEventListener("drop", (e) => {
            e.preventDefault();
            dropzone.classList.remove("is-dragover");
            const dropped = e.dataTransfer?.files?.[0];
            if (dropped) {
                setPaneFile(side, dropped);
            }
        });
    }
}

function resetAll() {
    stopCountdown();
    state.lastResult = null;
    state.activeSpanIndex = -1;
    showValidation("");
    renderExtractionWarnings({ doc1: [], doc2: [] });

    for (const side of [1, 2]) {
        document.getElementById(`text${side}`).value = "";
        setPaneFile(side, null);
        setPaneMode(side, "input");
    }

    document.getElementById("reviewToolbar").hidden = true;
    const resultsBody = document.getElementById("resultsBody");
    resultsBody.className = "results-empty";
    const h2 = document.createElement("h2");
    h2.textContent = "Comparison Summary";
    const p1 = document.createElement("p");
    p1.textContent =
        "Add two drafts above and select Compare Documents to inspect directional containment, overlap band, confidence, signal contributions, and matched passage diffs.";
    const disc = document.createElement("p");
    disc.className = "disclaimer-line";
    disc.textContent =
        "Text overlap is not proof of unauthorized copying. Review the matched passages.";
    resultsBody.replaceChildren(h2, p1, disc);
}

function swapSides() {
    const f1 = state.files[1];
    const f2 = state.files[2];
    const t1 = document.getElementById("text1").value;
    const t2 = document.getElementById("text2").value;

    document.getElementById("text1").value = t2;
    document.getElementById("text2").value = t1;
    setPaneFile(1, f2);
    setPaneFile(2, f1);
    setPaneMode(1, "input");
    setPaneMode(2, "input");
}

function loadSamplePair() {
    setPaneFile(1, null);
    setPaneFile(2, null);
    document.getElementById("profileSelect").value = "essay";
    document.getElementById("ruleHeaders").checked = true;
    document.getElementById("ruleEntities").checked = true;
    document.getElementById("text1").value = SAMPLE_A;
    document.getElementById("text2").value = SAMPLE_B;
    setPaneMode(1, "input");
    setPaneMode(2, "input");
    updatePaneMeta(1);
    updatePaneMeta(2);
    updateCompareButtonState();
}

document.addEventListener("DOMContentLoaded", () => {
    setupDropzones();
    setupSyncedScroll();

    document.getElementById("profileSelect").addEventListener("change", (e) => {
        const isCode = e.target.value === "code";
        document.getElementById("ruleHeaders").checked = !isCode;
        document.getElementById("ruleEntities").checked = !isCode;
    });

    document.getElementById("loadSampleBtn").addEventListener("click", loadSamplePair);
    document.getElementById("swapBtn").addEventListener("click", swapSides);
    document.getElementById("resetBtn").addEventListener("click", resetAll);
    document.getElementById("compareBtn").addEventListener("click", handleCompare);
    document.getElementById("cancelBtn").addEventListener("click", () => {
        state.abortController?.abort();
    });

    document.getElementById("prevMatchBtn").addEventListener("click", () => {
        selectMatch(state.activeSpanIndex - 1);
    });
    document.getElementById("nextMatchBtn").addEventListener("click", () => {
        selectMatch(state.activeSpanIndex + 1);
    });

    document.getElementById("onlyMatchesToggle").addEventListener("change", refreshPreviews);
    document.getElementById("showKeywordsToggle").addEventListener("change", refreshPreviews);

    document.addEventListener("keydown", (e) => {
        if (!state.lastResult?.spans?.length) {
            return;
        }
        if (e.altKey && e.key === "ArrowDown") {
            e.preventDefault();
            selectMatch(state.activeSpanIndex + 1);
        } else if (e.altKey && e.key === "ArrowUp") {
            e.preventDefault();
            selectMatch(state.activeSpanIndex - 1);
        }
    });
});
