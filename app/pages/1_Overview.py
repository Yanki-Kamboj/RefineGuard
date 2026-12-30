"""Exchanger Overview page: KPIs, R_f trend with P5-P95 band, and diagnosis summary."""

from __future__ import annotations

import streamlit as st

from app.components.banners import disclaimer_footer, forbidden_word_check, status_banner
from app.components.charts import rf_trend_figure
from app.components.client import get_data_source
from app.components.display import load_register
from app.components.overview_logic import build_overview_view_model, fetch_steady_pages


def main() -> None:
    """Render the Exchanger Overview page."""
    st.set_page_config(page_title="Exchanger Overview — RefineGuard 2.0", layout="wide")

    source = get_data_source()
    exchangers = source.list_exchangers()
    if not exchangers:
        status_banner({"status": "no_complete_run"})
        disclaimer_footer()
        return

    ids = [str(ex["exchanger_id"]) for ex in exchangers]
    default_id = st.session_state.get("selected_exchanger_id", ids[0])
    default_idx = ids.index(default_id) if default_id in ids else 0
    selected_id = st.selectbox("Exchanger", ids, index=default_idx, key="overview_exchanger")
    if selected_id is None:
        disclaimer_footer()
        return

    payload = source.dashboard(selected_id)
    if payload.get("status") == "no_complete_run":
        status_banner(payload)
        disclaimer_footer()
        return

    steady_items, total_items, truncated = fetch_steady_pages(source, selected_id, max_rows=5000)
    view = build_overview_view_model(
        exchanger_id=selected_id,
        payload=payload,
        steady_items=steady_items,
        total_steady_items=total_items,
        register=load_register(),
    )

    st.title(view["header"])
    st.caption(view["window_caption"])
    st.caption(view["mode_badge"])
    status_banner(payload)

    if truncated:
        warn_msg = "Steady-results chart is truncated to the first 5000 steady rows."
        forbidden_word_check(warn_msg)
        st.warning(warn_msg)

    cols = st.columns(4)
    for col, key in zip(cols, ("kappa", "latest_rf", "latest_u", "balance_pass"), strict=True):
        kpi = view["kpis"][key]
        with col:
            st.metric(label=kpi["label"], value=kpi["value"])
            if kpi["caption"]:
                st.caption(kpi["caption"])

    try:
        fig = rf_trend_figure(view["steady_df"], view["mode"])
        st.plotly_chart(fig, use_container_width=True)
    except ValueError as exc:
        st.info(str(exc))

    st.caption(view["assumptions_caption"])

    st.subheader("Steady-Row Diagnosis Summary")
    if view["diagnosis_rows"]:
        st.table(view["diagnosis_rows"])
    else:
        st.info("No diagnosis summary rows available.")
    st.caption(view["diagnosis_caption"])

    disclaimer_footer()


if __name__ == "__main__":
    main()
