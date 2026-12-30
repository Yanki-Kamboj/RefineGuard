"""Status banners, disclaimer footer, and forbidden-word guards."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

_FORBIDDEN_PHRASES: tuple[str, ...] = (
    "digital twin",
    "shutdown",
    "must clean",
    "schedule",
    "accurate to",
    "predicts failure",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DISCLAIMER_PATH = _REPO_ROOT / "docs" / "disclaimer.md"
_FALLBACK_DISCLAIMER = (
    "Decision support only. Not validated on plant data. "
    "Not affiliated with any refinery or company."
)


def forbidden_word_check(text: str) -> None:
    """Raise ``ValueError`` if ``text`` contains any prohibited directive phrase."""
    lowered = text.lower()
    for phrase in _FORBIDDEN_PHRASES:
        if phrase in lowered:
            raise ValueError(f"Forbidden phrase {phrase!r} detected in UI text: {text!r}")


def status_banner_messages(run_status: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return ``(level, message)`` tuples for the active run status without Streamlit."""
    if run_status.get("status") == "no_complete_run":
        msg = "No completed analysis. Upload data and run analysis."
        forbidden_word_check(msg)
        return [("info", msg)]

    messages: list[tuple[str, str]] = []
    if run_status.get("mode") == "relative":
        msg = "Relative R_f: change since first steady window. No absolute claim."
        forbidden_word_check(msg)
        messages.append(("warning", msg))

    forecast = run_status.get("forecast")
    if isinstance(forecast, Mapping) and forecast.get("state") == "suppressed":
        reasons = forecast.get("reasons", [])
        reason_str = ", ".join(str(r) for r in reasons) if reasons else "gate requirements not met"
        msg = f"Forecast suppressed: {reason_str}."
        forbidden_word_check(msg)
        messages.append(("info", msg))

    return messages


def status_banner(run_status: Mapping[str, Any]) -> None:
    """Render status banners via Streamlit ``st.info`` / ``st.warning`` / ``st.error``."""
    for level, message in status_banner_messages(run_status):
        if level == "warning":
            st.warning(message)
        elif level == "error":
            st.error(message)
        else:
            st.info(message)


def read_disclaimer_text(disclaimer_path: Path | None = None) -> str:
    """Load ``docs/disclaimer.md`` or log a warning and return the fallback text."""
    path = disclaimer_path or _DEFAULT_DISCLAIMER_PATH
    if path.is_file():
        text = path.read_text(encoding="utf-8").strip()
    else:
        logger.warning("Disclaimer file missing at %s; rendering fallback disclaimer.", path)
        text = _FALLBACK_DISCLAIMER
    forbidden_word_check(text)
    return text


def disclaimer_footer() -> None:
    """Render the standard RefineGuard disclaimer footer in Streamlit."""
    st.divider()
    st.caption(read_disclaimer_text())
