export async function compareDocuments(formData, signal) {
    const response = await fetch("/check", {
        method: "POST",
        body: formData,
        signal,
    });
    const data = await response.json();
    if (!response.ok || data.error) {
        throw new Error(data.error || "Unable to compare documents.");
    }
    return data;
}

export async function deleteReport(reportId, csrfToken) {
    const response = await fetch(`/api/report/${encodeURIComponent(reportId)}`, {
        method: "DELETE",
        headers: {
            "X-CSRF-Token": csrfToken || "",
        },
    });
    const data = await response.json();
    if (!response.ok || data.error) {
        throw new Error(data.error || "Failed to delete session data.");
    }
    return data;
}

export function exportPdfUrl(reportId) {
    return `/export/${encodeURIComponent(reportId)}`;
}

export function exportJsonUrl(reportId) {
    return `/api/report/${encodeURIComponent(reportId)}`;
}
