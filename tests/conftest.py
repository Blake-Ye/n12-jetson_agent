"""Pytest global fixtures to keep tests isolated from local `.env` secrets."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N12_DISABLE_DOTENV", "1")
