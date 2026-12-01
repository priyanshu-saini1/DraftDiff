"""Flask routes for DraftDiff workbench, limits page, session-bound API, and PDF export."""

from __future__ import annotations

import json
import logging
import secrets
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    current_app,
    g,
    jsonify,
    render_template,
    request,
    send_file,
)

from draftdiff.nlp.analyzer import analyze_documents, is_model_loaded
from draftdiff.nlp.extractor import (
    ExtractionError,
    ExtractionOutput,
    extract_text_from_paste,
    extract_text_from_upload,
)
from draftdiff.nlp.profiles import IgnoreRules, load_calibration
from draftdiff.services.pdf_report import build_pdf_report

logger = logging.getLogger(__name__)

bp = Blueprint("draftdiff", __name__)

SESSION_COOKIE = "draftdiff_sid"
CSRF_COOKIE = "draftdiff_csrf"
METRICS_PATH = Path(__file__).resolve().parent.parent / "eval" / "metrics.json"


def _parse_bool(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _ensure_session_tokens() -> tuple[str, str]:
    sid = request.cookies.get(SESSION_COOKIE)
    csrf = request.cookies.get(CSRF_COOKIE)
    if not sid:
        sid = secrets.token_urlsafe(24)
        g.new_session_id = sid
    if not csrf:
        csrf = secrets.token_urlsafe(24)
        g.new_csrf_token = csrf
    g.session_id = sid
    g.csrf_token = csrf
    return sid, csrf


@bp.before_app_request
def _bind_session() -> None:
    _ensure_session_tokens()


@bp.after_app_request
def _attach_session_cookies(response: Any) -> Any:
    secure_cookie = request.is_secure
    if getattr(g, "new_session_id", None):
        response.set_cookie(
            SESSION_COOKIE,
            g.new_session_id,
            httponly=True,
            samesite="Lax",
            secure=secure_cookie,
        )
    if getattr(g, "new_csrf_token", None):
        response.set_cookie(
            CSRF_COOKIE,
            g.new_csrf_token,
            httponly=False,
            samesite="Lax",
            secure=secure_cookie,
        )
    return response


def _verify_csrf() -> bool:
    cookie_token = request.cookies.get(CSRF_COOKIE)
    header_token = request.headers.get("X-CSRF-Token")
    return bool(
        cookie_token and header_token and secrets.compare_digest(cookie_token, header_token)
    )


def _resolve_document(
    *,
    file_key: str,
    text_key: str,
    name_key: str,
    default_label: str,
    allowed_extensions: frozenset[str],
    max_text_chars: int,
    max_words: int,
    json_body: dict[str, Any] | None = None,
) -> ExtractionOutput:
    uploaded = request.files.get(file_key)
    if uploaded and (uploaded.filename or "").strip():
        return extract_text_from_upload(
            uploaded,
            allowed_extensions=allowed_extensions,
            max_chars=max_text_chars,
            max_words=max_words,
        )

    source = json_body if json_body is not None else request.form
    pasted = source.get(text_key)
    custom_name = str(source.get(name_key) or "").strip() or default_label
    if isinstance(pasted, str) and pasted.strip():
        return extract_text_from_paste(
            pasted,
            custom_name,
            max_chars=max_text_chars,
            max_words=max_words,
        )

    raise ExtractionError(f"Provide either a file or pasted text for {default_label}.")


def _parse_ignore_rules(source: Any, profile_name: str) -> IgnoreRules:
    raw_rules = None
    if isinstance(source, dict) and isinstance(source.get("ignore_rules"), dict):
        raw_rules = source["ignore_rules"]
    elif hasattr(source, "get") and isinstance(source.get("ignore_rules"), str):
        try:
            parsed = json.loads(source.get("ignore_rules") or "{}")
            if isinstance(parsed, dict):
                raw_rules = parsed
        except ValueError:
            raw_rules = None

    getter = raw_rules if raw_rules is not None else source
    default_mask = profile_name != "code"
    default_headers = profile_name != "code"

    return IgnoreRules(
        ignore_headers=_parse_bool(getter.get("ignore_headers"), default=default_headers),
        ignore_quotes=_parse_bool(getter.get("ignore_quotes"), default=False),
        ignore_references=_parse_bool(getter.get("ignore_references"), default=False),
        ignore_questions=_parse_bool(getter.get("ignore_questions"), default=False),
        mask_entities=_parse_bool(getter.get("mask_entities"), default=default_mask),
        template_text=str(getter.get("template_text") or "")[:20_000],
    )


@bp.route("/", methods=["GET"])
def home() -> str:
    return render_template("index.html", csrf_token=getattr(g, "csrf_token", ""))


@bp.route("/limits", methods=["GET"])
def limits() -> str:
    cal = load_calibration()
    metrics = {}
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    cfg = current_app.config["DRAFTDIFF_CONFIG"]
    return render_template(
        "limits.html",
        calibration=cal,
        metrics=metrics,
        ttl_minutes=cfg.result_ttl_seconds // 60,
        max_upload_mb=cfg.max_content_length // (1024 * 1024),
        max_words=cfg.max_words,
    )


@bp.route("/health", methods=["GET"])
def health() -> Any:
    cfg = current_app.config["DRAFTDIFF_CONFIG"]
    store = current_app.extensions["result_store"]
    return jsonify(
        {
            "status": "ok",
            "model": cfg.model_name,
            "model_loaded": is_model_loaded(cfg.model_name),
            "active_sessions": store.active_count(),
            "ttl_seconds": cfg.result_ttl_seconds,
        }
    )


@bp.route("/check", methods=["POST"])
@bp.route("/api/check", methods=["POST"])
def check() -> Any:
    cfg = current_app.config["DRAFTDIFF_CONFIG"]
    store = current_app.extensions["result_store"]
    encoder = current_app.extensions.get("semantic_encoder")
    json_body = request.get_json(silent=True) if request.is_json else None
    source = json_body if json_body is not None else request.form

    try:
        doc1 = _resolve_document(
            file_key="file1",
            text_key="text1",
            name_key="name1",
            default_label="Document A",
            allowed_extensions=cfg.allowed_extensions,
            max_text_chars=cfg.max_text_chars,
            max_words=cfg.max_words,
            json_body=json_body,
        )
        doc2 = _resolve_document(
            file_key="file2",
            text_key="text2",
            name_key="name2",
            default_label="Document B",
            allowed_extensions=cfg.allowed_extensions,
            max_text_chars=cfg.max_text_chars,
            max_words=cfg.max_words,
            json_body=json_body,
        )
    except ExtractionError as exc:
        return jsonify({"error": str(exc)}), 400

    profile_name = str(source.get("profile") or "essay").strip().lower()
    if profile_name not in {"essay", "resume", "code"}:
        profile_name = "essay"

    ignore_rules = _parse_ignore_rules(source, profile_name)

    try:
        comparison = analyze_documents(
            doc1.text,
            doc2.text,
            doc1.filename,
            doc2.filename,
            profile_name=profile_name,
            ignore_rules=ignore_rules,
            encoder=encoder,
            model_name=cfg.model_name,
            extraction_warnings1=doc1.warnings,
            extraction_warnings2=doc2.warnings,
            quality1=doc1.quality,
            quality2=doc2.quality,
        )
    except Exception as exc:
        logger.error("Document comparison failed (%s)", type(exc).__name__)
        return jsonify({"error": "Internal error while comparing documents."}), 500

    payload = comparison.to_dict(
        preview_char_limit=cfg.preview_char_limit,
        common_words_limit=cfg.common_words_limit,
    )
    report_id, expires_at_epoch, ttl_s = store.save(payload, session_id=g.session_id)
    payload["report_id"] = report_id
    payload["analysis_id"] = report_id  # deprecated alias
    payload["expires_at_epoch"] = expires_at_epoch
    payload["expires_in_seconds"] = ttl_s
    return jsonify(payload)


def _lookup_for_session(
    report_id: str | None,
) -> tuple[dict[str, Any] | None, tuple[Any, int] | None]:
    store = current_app.extensions["result_store"]
    if report_id:
        status, payload, _ = store.get_with_status(report_id, session_id=g.session_id)
        if status == "gone":
            return None, (
                jsonify(
                    {
                        "error": "This comparison report has expired or been deleted.",
                        "code": "report_gone",
                    }
                ),
                410,
            )
        if status == "forbidden":
            return None, (jsonify({"error": "Report belongs to another browser session."}), 403)
        if status == "not_found" or payload is None:
            return None, (jsonify({"error": "Comparison report not found."}), 404)
        return payload, None

    latest = store.latest_for_session(session_id=g.session_id)
    if latest is None:
        return None, (jsonify({"error": "No active comparison report in this session."}), 400)
    return latest, None


@bp.route("/api/report/<report_id>", methods=["GET"])
def get_report(report_id: str) -> Any:
    payload, error_resp = _lookup_for_session(report_id)
    if error_resp is not None:
        return error_resp
    return jsonify(payload)


@bp.route("/api/report/<report_id>", methods=["DELETE"])
@bp.route("/report/<report_id>", methods=["DELETE"])
def delete_report(report_id: str) -> Any:
    if not _verify_csrf():
        return jsonify({"error": "Missing or invalid CSRF token."}), 403

    store = current_app.extensions["result_store"]
    outcome = store.delete(report_id, session_id=g.session_id)
    if outcome == "forbidden":
        return jsonify({"error": "Cannot delete a report from another session."}), 403
    return jsonify({"deleted": True, "report_id": report_id})


@bp.route("/export", methods=["GET"])
@bp.route("/export/<report_id>", methods=["GET"])
@bp.route("/api/export/<report_id>", methods=["GET"])
def export(report_id: str | None = None) -> Any:
    target_id = report_id or request.args.get("id")
    payload, error_resp = _lookup_for_session(target_id)
    if error_resp is not None:
        return error_resp

    pdf_buffer = build_pdf_report(payload)
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name="draftdiff_report.pdf",
        mimetype="application/pdf",
    )
