function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildWordRegex(commonWords) {
    const cleaned = (commonWords || [])
        .map((w) => String(w || "").trim())
        .filter(Boolean)
        .sort((a, b) => b.length - a.length);
    if (!cleaned.length) {
        return null;
    }
    return new RegExp(`\\b(?:${cleaned.map(escapeRegExp).join("|")})\\b`, "gi");
}

function appendTextWithKeywords(parent, text, wordRegex) {
    if (!text) {
        return;
    }
    if (!wordRegex) {
        parent.appendChild(document.createTextNode(text));
        return;
    }
    wordRegex.lastIndex = 0;
    let cursor = 0;
    let match;
    while ((match = wordRegex.exec(text)) !== null) {
        if (match.index > cursor) {
            parent.appendChild(document.createTextNode(text.slice(cursor, match.index)));
        }
        const kw = document.createElement("span");
        kw.className = "kw-highlight";
        kw.textContent = match[0];
        parent.appendChild(kw);
        cursor = wordRegex.lastIndex;
        if (match[0].length === 0) {
            wordRegex.lastIndex += 1;
        }
    }
    if (cursor < text.length) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
    }
}

function nonOverlappingSegments(text, spans, side) {
    const raw = [];
    for (const sp of spans || []) {
        const start = side === 1 ? sp.start1 : sp.start2;
        const end = side === 1 ? sp.end1 : sp.end2;
        if (typeof start !== "number" || typeof end !== "number" || end <= start) {
            continue;
        }
        raw.push({
            start: Math.max(0, start),
            end: Math.min(text.length, end),
            spanId: sp.id,
            matchType: sp.match_type,
        });
    }
    raw.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));

    const segments = [];
    for (const item of raw) {
        const prev = segments[segments.length - 1];
        if (!prev || item.start >= prev.end) {
            segments.push({
                start: item.start,
                end: item.end,
                spanIds: [item.spanId],
                matchType: item.matchType,
            });
        } else {
            // Priority: exact > near_exact > semantic; extend end if needed
            if (item.end > prev.end) {
                prev.end = item.end;
            }
            if (!prev.spanIds.includes(item.spanId)) {
                prev.spanIds.push(item.spanId);
            }
            if (item.matchType === "exact") {
                prev.matchType = "exact";
            } else if (item.matchType === "near_exact" && prev.matchType === "semantic") {
                prev.matchType = "near_exact";
            }
        }
    }
    return segments;
}

function renderParagraphContent(paragraphText, baseOffset, segments, wordRegex) {
    const frag = document.createDocumentFragment();
    const pEnd = baseOffset + paragraphText.length;
    let cursor = baseOffset;

    for (const seg of segments) {
        if (seg.end <= baseOffset || seg.start >= pEnd) {
            continue;
        }
        const s = Math.max(seg.start, baseOffset);
        const e = Math.min(seg.end, pEnd);
        if (s > cursor) {
            appendTextWithKeywords(frag, paragraphText.slice(cursor - baseOffset, s - baseOffset), wordRegex);
        }
        const mark = document.createElement("mark");
        mark.className = `span-mark span-${seg.matchType}`;
        mark.dataset.spanIds = seg.spanIds.join(",");
        appendTextWithKeywords(mark, paragraphText.slice(s - baseOffset, e - baseOffset), wordRegex);
        frag.appendChild(mark);
        cursor = e;
    }

    if (cursor < pEnd) {
        appendTextWithKeywords(frag, paragraphText.slice(cursor - baseOffset), wordRegex);
    }
    return frag;
}

export function renderDocumentPreview(container, text, spans, commonWords, side, options = {}) {
    const { onlyMatches = false, showKeywords = false } = options;
    const wordRegex = showKeywords ? buildWordRegex(commonWords) : null;
    const segments = nonOverlappingSegments(text, spans, side);
    const fragment = document.createDocumentFragment();

    const paragraphs = text.split("\n\n");
    let offset = 0;
    let skippedCount = 0;

    const flushSkipped = () => {
        if (skippedCount <= 0) {
            return;
        }
        const divider = document.createElement("div");
        divider.className = "skipped-divider";
        divider.textContent = `… ${skippedCount} unmatched paragraph${skippedCount === 1 ? "" : "s"} hidden …`;
        fragment.appendChild(divider);
        skippedCount = 0;
    };

    paragraphs.forEach((para, idx) => {
        const pStart = offset;
        const pEnd = pStart + para.length;
        offset = pEnd + 2; // + "\n\n"

        const hasMatch = segments.some((seg) => seg.end > pStart && seg.start < pEnd);
        if (onlyMatches && !hasMatch) {
            skippedCount += 1;
            return;
        }

        flushSkipped();
        const pEl = document.createElement("p");
        pEl.className = hasMatch ? "preview-para has-match" : "preview-para";
        pEl.dataset.paraIndex = String(idx);
        pEl.appendChild(renderParagraphContent(para, pStart, segments, wordRegex));
        fragment.appendChild(pEl);
    });

    flushSkipped();

    if (!fragment.childNodes.length) {
        const empty = document.createElement("p");
        empty.className = "preview-para-empty";
        empty.textContent = onlyMatches
            ? "No matched passages found under the current thresholds."
            : "Document is empty.";
        fragment.appendChild(empty);
    }

    container.replaceChildren(fragment);
}

export function focusSpanInPanes(spanId) {
    document.querySelectorAll(".span-mark.is-focused").forEach((el) => {
        el.classList.remove("is-focused");
    });

    for (const containerId of ["previewContent1", "previewContent2"]) {
        const box = document.getElementById(containerId);
        if (!box) {
            continue;
        }
        const matchEl = [...box.querySelectorAll(".span-mark")].find((mark) => {
            const ids = (mark.dataset.spanIds || "").split(",");
            return ids.includes(String(spanId));
        });
        if (matchEl) {
            matchEl.classList.add("is-focused");
            const top = matchEl.offsetTop - box.clientHeight * 0.35;
            box.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
        }
    }
}
