"""Shared pytest fixtures for DraftDiff tests."""

from __future__ import annotations

import pytest

from draftdiff import create_app
from tests.helpers import DeterministicTestEncoder


@pytest.fixture()
def stub_encoder() -> DeterministicTestEncoder:
    return DeterministicTestEncoder()


@pytest.fixture()
def app(stub_encoder: DeterministicTestEncoder):
    return create_app(
        config_overrides={"TESTING": True},
        semantic_encoder=stub_encoder,
    )


@pytest.fixture()
def client(app):
    return app.test_client()
