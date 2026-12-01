"""Integration tests for privacy, fixed TTL, 410 Gone, CSRF delete, and PDF export."""

from __future__ import annotations

import io
import logging
import time

import pymupdf

from draftdiff import InMemoryRequest, create_app
from draftdiff.services.result_store import ResultStore
from tests.helpers import DeterministicTestEncoder


def test_in_memory_request_never_spools_uploads_to_disk() -> None:
    req = InMemoryRequest.from_values()
    stream = req._get_file_stream(
        total_content_length=2 * 1024 * 1024, content_type="application/pdf"
    )
    assert isinstance(stream, io.BytesIO)


def test_fixed_ttl_expiry_and_tombstone_410_gone(monkeypatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    app = create_app(
        config_overrides={"TESTING": True, "RESULT_TTL_SECONDS": 1800},
        semantic_encoder=DeterministicTestEncoder(),
    )
    client = app.test_client()

    res = client.post(
        "/check",
        json={
            "text1": (
                "Distributed systems tolerate partial node crashes via consensus logs reliably."
            ),
            "text2": (
                "Distributed systems tolerate partial node crashes via consensus logs reliably."
            ),
        },
    )
    assert res.status_code == 200
    rid = res.get_json()["report_id"]

    # Accessing at t=1700 must NOT extend the 1800s fixed TTL
    clock[0] = 1700.0
    r_ok = client.get(f"/api/report/{rid}")
    assert r_ok.status_code == 200
    assert r_ok.get_json()["expires_in_seconds"] == 1100

    # At t=2800 (past 1000 + 1800), report must expire -> 410 Gone
    clock[0] = 2800.0
    r_gone = client.get(f"/api/report/{rid}")
    assert r_gone.status_code == 410
    assert r_gone.get_json()["code"] == "report_gone"

    e_gone = client.get(f"/export/{rid}")
    assert e_gone.status_code == 410


def test_session_binding_csrf_and_idempotent_delete(app) -> None:
    client_a = app.test_client()
    client_b = app.test_client()

    res = client_a.post(
        "/check",
        json={
            "text1": "Neural networks encode lexical similarity across structured paragraphs.",
            "text2": "Neural networks encode lexical similarity across structured paragraphs.",
        },
    )
    rid = res.get_json()["report_id"]
    csrf_cookie = client_a.get_cookie("draftdiff_csrf").value

    # Session B cannot read or delete Session A's report
    assert client_b.get(f"/api/report/{rid}").status_code == 403
    assert client_b.get(f"/export/{rid}").status_code == 403

    # DELETE without CSRF header must fail with 403
    assert client_a.delete(f"/api/report/{rid}").status_code == 403

    # Valid DELETE succeeds and is idempotent
    d1 = client_a.delete(f"/api/report/{rid}", headers={"X-CSRF-Token": csrf_cookie})
    assert d1.status_code == 200 and d1.get_json()["deleted"] is True

    d2 = client_a.delete(f"/api/report/{rid}", headers={"X-CSRF-Token": csrf_cookie})
    assert d2.status_code == 200 and d2.get_json()["deleted"] is True

    # Subsequent GET or export returns 410 Gone
    assert client_a.get(f"/api/report/{rid}").status_code == 410
    assert client_a.get(f"/export/{rid}").status_code == 410


def test_on_demand_pdf_export_contains_draftdiff_branding_and_disclaimer(client) -> None:
    res = client.post(
        "/check",
        json={
            "text1": "Automated document comparison highlights exact copied spans clearly.",
            "text2": "Automated document comparison highlights exact copied spans clearly.",
        },
    )
    rid = res.get_json()["report_id"]

    pdf_res = client.get(f"/export/{rid}")
    assert pdf_res.status_code == 200
    assert pdf_res.mimetype == "application/pdf"
    assert "draftdiff_report.pdf" in pdf_res.headers.get("Content-Disposition", "")
    assert pdf_res.data.startswith(b"%PDF-")

    with pymupdf.open(stream=pdf_res.data, filetype="pdf") as pdf:
        full_text = "\n".join(page.get_text("text") for page in pdf)
    assert "DraftDiff" in full_text
    assert (
        "Text overlap is not proof of unauthorized copying. Review the matched passages."
        in full_text
    )


def test_document_text_is_never_logged(client, caplog) -> None:
    secret_phrase = "CONFIDENTIAL_CANARY_STRING_99481"
    with caplog.at_level(logging.DEBUG):
        res = client.post(
            "/check",
            json={
                "text1": f"{secret_phrase} appears inside a long technical sentence here.",
                "text2": f"{secret_phrase} appears inside a long technical sentence here.",
            },
        )
    assert res.status_code == 200
    assert secret_phrase not in caplog.text


def test_max_concurrent_sessions_evicts_oldest_to_410_tombstone() -> None:
    store = ResultStore(ttl_seconds=1800, max_items=2)
    id1, _, _ = store.save({"sample": 1}, session_id="s1")
    id2, _, _ = store.save({"sample": 2}, session_id="s1")
    id3, _, _ = store.save({"sample": 3}, session_id="s1")

    st1, _, _ = store.get_with_status(id1, session_id="s1")
    st2, _, _ = store.get_with_status(id2, session_id="s1")
    st3, _, _ = store.get_with_status(id3, session_id="s1")
    assert st1 == "gone"
    assert st2 == "ok"
    assert st3 == "ok"


def test_oversized_upload_returns_413_json() -> None:
    small_app = create_app(
        config_overrides={"TESTING": True, "MAX_CONTENT_LENGTH": 128},
        semantic_encoder=DeterministicTestEncoder(),
    )
    small_client = small_app.test_client()
    res = small_client.post("/check", data={"text1": "x" * 512, "text2": "y" * 512})
    assert res.status_code == 413
    assert "size limit" in res.get_json()["error"]
