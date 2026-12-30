"""Performance and Fouling Evidence page: balance, references, forecast, and uncertainty."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.banners import disclaimer_footer, forbidden_word_check, status_banner
from app.components.charts import balance_histogram
from app.components.client import get_data_source
from app.components.display import assert_display_contract, format_interval, format_value
from app.components.evidence import (
    balance_summary,
    forecast_panel,
    reference_table,
    uncertainty_note,
)
from app.components.overview_logic import fetch_steady_pages


def main() -> None:
    """Render the Performance and Fouling Evidence page."""
    st.set_page_config(
        page_title="Performance & Fouling Evidence — RefineGuard 2.0", layout="wide"
    )
    title = "Performance and Fouling Evidence"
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
    selected_id = st.selectbox("Exchanger", ids, index=default_idx, key="evidence_exchanger")
    if selected_id is None:
        disclaimer_footer()
        return

    dash = source.dashboard(selected_id)
    if dash.get("status") == "no_complete_run":
        status_banner(dash)
        disclaimer_footer()
        return

    status_banner(dash)
    dw = dash.get("data_window", {})
    data_window_str = f"{dw.get('start', '')}..{dw.get('end', '')}"

    steady_items, _, _ = fetch_steady_pages(source, selected_id, max_rows=5000)
    steady_df = pd.DataFrame(steady_items)

    # Section A: Heat balance
    st.subheader("A. Energy Balance Verification")
    bsum = balance_summary(steady_df, data_window=data_window_str)
    for key in ("within_count", "total_count", "pass_pct", "median_error_pct"):
        assert_display_contract(bsum[key])
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Within ±5 %", format_value(bsum["pass_pct"], decimals=1))
    with c2:
        st.metric("Median balance error", format_value(bsum["median_error_pct"], decimals=2))
    with c3:
        st.metric("Steady rows evaluated", format_value(bsum["total_count"], decimals=0))

    try:
        st.plotly_chart(balance_histogram(steady_df), use_container_width=True)
    except ValueError as exc:
        st.info(str(exc))

    # Section B: Reference windows
    st.subheader("B. Clean-Reference Calibration Windows")
    ref_payload = source.reference_windows(selected_id)
    min_windows = int(ref_payload.get("min_windows", 5))
    win_rows = reference_table(ref_payload.get("items", []), data_window=data_window_str)
    n_accepted = sum(1 for r in win_rows if r["accepted"])
    cap_txt = (
        f"Minimum {min_windows} qualified windows required for absolute calibration mode; "
        f"accepted windows: {n_accepted}."
    )
    forbidden_word_check(cap_txt)
    st.caption(cap_txt)
    if win_rows:
        display_rows = [
            {
                "Accepted": "YES" if r["accepted"] else "NO",
                "Start": r["start"],
                "End": r["end"],
                "Steady rows": r["n_steady"],
                "Ratio": format_value(r["ratio"]),
                "MK p-value": f"{r['mk_p_value']:.4f}",
                "Reason": r["reason"],
            }
            for r in win_rows
        ]
        st.dataframe(display_rows, use_container_width=True)
    else:
        st.info("No candidate post-cleaning reference windows in this run.")

    # Section C: Forecast panel
    st.subheader("C. Fouling Growth Forecast & Gating")
    fc_raw = source.forecast(selected_id)
    fc_view = forecast_panel(fc_raw)
    st.write(f"**Gate state:** `{fc_view['state']}` (`{fc_view['physics_model']}`)")
    st.info(fc_view["note"])
    if fc_view["reasons"]:
        st.write("Reasons:", ", ".join(fc_view["reasons"]))
    if fc_view["a_fit"] is not None and fc_view["b_fit"] is not None:
        assert_display_contract(fc_view["a_fit"])
        assert_display_contract(fc_view["b_fit"])
        fc1, fc2 = st.columns(2)
        with fc1:
            st.metric("Fitted a", format_value(fc_view["a_fit"]))
            st.caption(format_interval(fc_view["a_fit"]))
        with fc2:
            st.metric("Fitted b", format_value(fc_view["b_fit"]))
            st.caption(format_interval(fc_view["b_fit"]))

    # Section D: Uncertainty note
    st.subheader("D. Uncertainty Attribution")
    st.write(uncertainty_note(dash))

    disclaimer_footer()


if __name__ == "__main__":
    main()
