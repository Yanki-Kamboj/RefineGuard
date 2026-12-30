"""Cleaning Decision Support page: options, breakeven, sensitivity, and guardrails."""

from __future__ import annotations

import streamlit as st

from app.components.banners import disclaimer_footer, forbidden_word_check, status_banner
from app.components.charts import sensitivity_bar
from app.components.client import get_data_source
from app.components.decision_view import (
    assumptions_panel,
    decision_disclaimer,
    options_table,
    recommendation_panel,
    sensitivity_table,
)
from app.components.display import assert_display_contract, format_value, load_register


def main() -> None:
    """Render the Cleaning Decision Support page."""
    st.set_page_config(
        page_title="Cleaning Decision Support — RefineGuard 2.0", layout="wide"
    )
    title = "Cleaning Decision Support"
    forbidden_word_check(title)
    st.title(title)

    source = get_data_source()
    exchangers = source.list_exchangers()
    if not exchangers:
        status_banner({"status": "no_complete_run"})
        disclaimer_footer()
        return

    ids = [str(ex["exchanger_id"]) for ex in exchangers]
    default_id = st.session_state.get("selected_exchanger_id", ids[0])
    default_idx = ids.index(default_id) if default_id in ids else 0
    selected_id = st.selectbox("Exchanger", ids, index=default_idx, key="decision_exchanger")
    if selected_id is None:
        disclaimer_footer()
        return

    dash = source.dashboard(selected_id)
    if dash.get("status") == "no_complete_run":
        status_banner(dash)
        disclaimer_footer()
        return

    status_banner(dash)
    dec = source.decision(selected_id)
    if dec.get("status") == "no_complete_run":
        status_banner(dec)
        disclaimer_footer()
        return

    # Section A: Recommendation state badge & text
    st.subheader("A. Engineering Review Recommendation")
    rec_view = recommendation_panel(dec)
    badge_msg = f"**State: `{rec_view['state']}`** — {rec_view['text']}"
    forbidden_word_check(badge_msg)
    if rec_view["badge_level"] == "warning":
        st.warning(badge_msg)
    else:
        st.info(badge_msg)
    if rec_view["reasons"]:
        st.write("Reasons:", ", ".join(rec_view["reasons"]))

    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric("P(clean now better)", format_value(rec_view["p_clean_better"]))
        st.caption(rec_view["p_clean_interval"])
    with k2:
        st.metric("Median ΔJ", format_value(rec_view["delta_j_p50"], decimals=0))
    with k3:
        st.metric("Breakeven b*", format_value(rec_view["b_star"]))

    # Section B: Options table
    st.subheader("B. Cleaning Options Comparison")
    opt_rows = options_table(dec)
    st.dataframe(
        [
            {
                "Option": r["name"],
                "Status": r["status_flag"],
                "Expected cost": format_value(r["expected_cost"], decimals=0),
                "Interval": r["interval_text"],
                "Notes": r["explanation"],
            }
            for r in opt_rows
        ],
        use_container_width=True,
    )

    # Section C: Breakeven b*
    st.subheader("C. Breakeven Fouling Growth Rate")
    breakeven_txt = (
        "Cleaning now is cheaper than continuing if fouling grows faster than b* "
        f"(median draw): {format_value(rec_view['b_star'])}. "
        f"Fitted growth: {format_value(rec_view['b_fitted'])}."
    )
    forbidden_word_check(breakeven_txt)
    st.write(breakeven_txt)

    # Section D: Sensitivity chart
    st.subheader("D. Monte Carlo Sensitivity (Spearman rho)")
    sens_rows = sensitivity_table(dec)
    if sens_rows:
        st.plotly_chart(sensitivity_bar(sens_rows), use_container_width=True)
    else:
        st.info("Sensitivity ranking unavailable because Monte Carlo decision draws were not run.")

    # Section E: Assumptions table
    st.subheader("E. Economic Assumptions Register")
    assump_rows = assumptions_panel(dec, load_register())
    st.dataframe(
        [
            {
                "ID": r["assumption_id"],
                "Value": format_value(r["value"]),
                "Status": r["status"],
                "Source": r["source"],
            }
            for r in assump_rows
        ],
        use_container_width=True,
    )

    # Section F: Read-only economic inputs
    st.subheader("F. Economic Inputs (Read-Only)")
    raw_inputs = dict(dec.get("economic_inputs", {}))
    in_cols = st.columns(max(1, len(raw_inputs)))
    for col, (k, vm) in zip(in_cols, raw_inputs.items(), strict=True):
        assert_display_contract(vm)
        with col:
            st.metric(k, format_value(vm, decimals=2))
    ro_caption = (
        "Economic inputs are displayed read-only from the run payload; "
        "interactive editing is not included in the MVP."
    )
    forbidden_word_check(ro_caption)
    st.caption(ro_caption)

    # Section G: Decision disclaimer + footer
    st.subheader("G. Governance & Scope")
    st.info(decision_disclaimer())
    disclaimer_footer()


if __name__ == "__main__":
    main()
