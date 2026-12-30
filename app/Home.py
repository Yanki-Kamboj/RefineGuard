"""RefineGuard 2.0 Streamlit Dashboard Entry Point."""

from __future__ import annotations

import streamlit as st

from app.components.banners import disclaimer_footer, forbidden_word_check, status_banner
from app.components.client import get_data_source
from app.components.display import mode_badge


def main() -> None:
    """Render the RefineGuard 2.0 home shell (no KPI metrics on Home)."""
    st.set_page_config(page_title="RefineGuard 2.0", layout="wide")
    title = "RefineGuard 2.0 — Preheat Train Fouling Intelligence"
    forbidden_word_check(title)
    st.title(title)

    source = get_data_source()
    exchangers = source.list_exchangers()

    if not exchangers:
        status_banner({"status": "no_complete_run"})
        disclaimer_footer()
        return

    ids = [str(ex["exchanger_id"]) for ex in exchangers]
    selected_id = st.selectbox("Select Exchanger", ids, key="selected_exchanger_id")
    if selected_id is None:
        disclaimer_footer()
        return

    payload = source.dashboard(selected_id)
    if payload.get("status") != "no_complete_run":
        n_windows = (
            payload.get("kappa", {})
            .get("n_windows", {})
            .get("value", "n")
        )
        badge = mode_badge(str(payload.get("mode", "relative")), n_windows=n_windows)
        forbidden_word_check(badge)
        st.caption(badge)

    status_banner(payload)
    disclaimer_footer()


if __name__ == "__main__":
    main()
