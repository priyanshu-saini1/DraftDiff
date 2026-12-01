"""Flask application factory with in-memory upload streaming and TTL cleanup."""

from __future__ import annotations

import atexit
import io
import logging
from pathlib import Path
from typing import Any

from flask import Flask, Request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge

from draftdiff.config import AppConfig
from draftdiff.nlp.analyzer import SemanticEncoder
from draftdiff.routes import bp
from draftdiff.services.result_store import ResultStore

BASE_DIR = Path(__file__).resolve().parent.parent


class InMemoryRequest(Request):
    """Force Werkzeug file uploads to stay in memory (BytesIO) up to MAX_CONTENT_LENGTH."""

    def _get_file_stream(
        self,
        total_content_length: int | None,
        content_type: str | None,
        filename: str | None = None,
        content_length: int | None = None,
    ) -> io.BytesIO:
        return io.BytesIO()


def create_app(
    config_overrides: dict[str, Any] | None = None,
    *,
    semantic_encoder: SemanticEncoder | None = None,
    start_sweeper: bool = True,
) -> Flask:
    """Create and configure the DraftDiff Flask application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    cfg = AppConfig.from_env()
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.request_class = InMemoryRequest
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_content_length
    app.config["DRAFTDIFF_CONFIG"] = cfg

    if config_overrides:
        app.config.update(config_overrides)

    ttl = int(app.config.get("RESULT_TTL_SECONDS", cfg.result_ttl_seconds))
    max_items = int(app.config.get("RESULT_MAX_ITEMS", cfg.result_max_items))
    sweeper_interval = int(
        app.config.get("SWEEPER_INTERVAL_SECONDS", cfg.sweeper_interval_seconds)
    )

    store = ResultStore(
        ttl_seconds=ttl,
        max_items=max_items,
        sweeper_interval_seconds=sweeper_interval,
    )
    if start_sweeper and not app.config.get("TESTING"):
        store.start_sweeper()
        atexit.register(store.stop_sweeper)

    app.extensions["result_store"] = store
    if semantic_encoder is not None:
        app.extensions["semantic_encoder"] = semantic_encoder

    app.register_blueprint(bp)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge) -> Any:
        limit_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return jsonify({"error": f"Uploaded payload exceeds the {limit_mb} MB size limit."}), 413

    return app
