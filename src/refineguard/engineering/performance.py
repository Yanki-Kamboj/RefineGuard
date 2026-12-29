"""End-to-end pure steady-state performance evaluation for one 1-2 TEMA E exchanger.

Convention note
---------------
``n_tubes_per_pass`` is the number of tubes carrying crude in a single pass.
Total bundle tube length is ``n_tubes_per_pass * n_passes * tube_length_per_pass``.
Confirm this convention against the exchanger datasheet and record confirmation
in ``docs/assumptions_register.md`` (entry ``GEO-01``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from refineguard.engineering.correction_factor import f_factor_1_2, f_factor_status
from refineguard.engineering.effectiveness import (
    consistency_check,
    effectiveness_1shell,
    heat_rate_from_effectiveness,
    ntu,
)
from refineguard.engineering.fouling_resistance import fouling_resistance
from refineguard.engineering.heat_duty import energy_balance_error, sensible_duty
from refineguard.engineering.heat_transfer import actual_u_from_duty, clean_u_outside
from refineguard.engineering.lmtd import check_terminal_approach, lmtd_counter
from refineguard.engineering.results import CalcResult
from refineguard.engineering.shell_side import (
    equivalent_diameter_square,
    equivalent_diameter_triangular,
    shell_h,
)
from refineguard.engineering.tube_side import tube_h
from refineguard.engineering.units import require_finite, require_positive


@dataclass(frozen=True)
class ExchangerGeometry:
    """Geometry specification for a 1-2 TEMA E shell-and-tube heat exchanger.

    ``n_tubes_per_pass`` is the number of tubes carrying crude in one pass.
    Total tube length for the bundle is ``n_tubes_per_pass * n_passes * tube_length_per_pass``.
    Confirm this convention against the datasheet (assumption ``GEO-01``).
    """

    n_tubes_per_pass: int
    n_passes: int
    tube_length_per_pass: float
    d_outer: float
    d_inner: float
    k_wall: float
    shell_pitch: float
    shell_diameter: float
    n_baffles: int
    area_outside_datasheet: float
    pitch_layout: str

    def __post_init__(self) -> None:
        if self.n_tubes_per_pass <= 0:
            raise ValueError(f"n_tubes_per_pass must be > 0, got {self.n_tubes_per_pass!r}")
        if self.n_passes != 2:
            raise ValueError("MVP supports 1-2 TEMA E only")
        require_positive("tube_length_per_pass", self.tube_length_per_pass)
        require_positive("d_outer", self.d_outer)
        require_positive("d_inner", self.d_inner)
        if self.d_outer <= self.d_inner:
            raise ValueError("d_outer must be > d_inner")
        require_positive("k_wall", self.k_wall)
        require_positive("shell_pitch", self.shell_pitch)
        if self.shell_pitch <= self.d_outer:
            raise ValueError("shell_pitch must be > d_outer")
        require_positive("shell_diameter", self.shell_diameter)
        if self.n_baffles < 0:
            raise ValueError(f"n_baffles must be >= 0, got {self.n_baffles!r}")
        require_positive("area_outside_datasheet", self.area_outside_datasheet)
        if self.pitch_layout not in {"triangular", "square"}:
            raise ValueError(
                f"pitch_layout must be 'triangular' or 'square', got {self.pitch_layout!r}"
            )

    @property
    def area_outside_computed(self) -> float:
        """Compute total outside tube surface area in m²."""
        return (
            self.n_tubes_per_pass
            * self.n_passes
            * self.tube_length_per_pass
            * math.pi
            * self.d_outer
        )

    def geometry_check(self, tolerance: float = 0.02) -> tuple[str, ...]:
        """Check computed outside area against the datasheet area."""
        require_positive("tolerance", tolerance)
        rel_diff = (
            abs(self.area_outside_computed - self.area_outside_datasheet)
            / self.area_outside_datasheet
        )
        if rel_diff > tolerance:
            return ("geometry_area_mismatch",)
        return ()


@dataclass(frozen=True)
class OperatingPoint:
    """Steady-state stream temperatures, flow rates, and bulk/wall properties."""

    m_cold: float
    m_hot: float
    t_hot_in: float
    t_hot_out: float
    t_cold_in: float
    t_cold_out: float
    cp_cold: float
    cp_hot: float
    rho_cold: float
    mu_cold_bulk: float
    mu_cold_wall: float
    k_cold: float
    mu_hot_bulk: float
    mu_hot_wall: float
    k_hot: float
    rho_hot: float

    def __post_init__(self) -> None:
        require_positive("m_cold", self.m_cold)
        require_positive("m_hot", self.m_hot)
        require_finite("t_hot_in", self.t_hot_in)
        require_finite("t_hot_out", self.t_hot_out)
        require_finite("t_cold_in", self.t_cold_in)
        require_finite("t_cold_out", self.t_cold_out)
        require_positive("cp_cold", self.cp_cold)
        require_positive("cp_hot", self.cp_hot)
        require_positive("rho_cold", self.rho_cold)
        require_positive("mu_cold_bulk", self.mu_cold_bulk)
        require_positive("mu_cold_wall", self.mu_cold_wall)
        require_positive("k_cold", self.k_cold)
        require_positive("mu_hot_bulk", self.mu_hot_bulk)
        require_positive("mu_hot_wall", self.mu_hot_wall)
        require_positive("k_hot", self.k_hot)
        require_positive("rho_hot", self.rho_hot)


@dataclass(frozen=True)
class PerformanceResult:
    """Aggregated steady-state thermal performance results."""

    q_cold: CalcResult
    q_hot: CalcResult
    balance_error_pct: CalcResult
    lmtd: CalcResult
    f_factor: CalcResult
    u_act: CalcResult
    effectiveness: CalcResult
    epsilon_check_q: CalcResult
    h_tube: CalcResult
    h_shell: CalcResult
    u_clean_phys: CalcResult
    rf_phys: CalcResult
    flags: tuple[str, ...]


def _nan_result(unit: str, method: str, flags: tuple[str, ...]) -> CalcResult:
    return CalcResult(value=math.nan, unit=unit, flags=flags, method=method)


def _dedupe_flags(*groups: tuple[str, ...]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for group in groups:
        for flag in group:
            seen[flag] = None
    return tuple(seen.keys())


def evaluate_steady_point(
    geom: ExchangerGeometry, op: OperatingPoint
) -> PerformanceResult:
    """Evaluate steady-state thermal performance for one operating point.

    Sign convention
    ---------------
    Both ``q_cold`` and ``q_hot`` are returned as positive duties in normal
    operation: ``q_cold`` is heat gained by the cold stream and ``q_hot`` is
    ``-sensible_duty(m_hot, cp_hot, t_hot_in, t_hot_out)`` (heat released by
    the hot stream).

    Notes
    -----
    - Crude mass flow per tube per pass is ``m_cold / n_tubes_per_pass``.
    - Shell cross-flow area uses the simplified Kern form
      ``A_s = D_s * ((pitch - d_outer) / pitch) * (tube_length_per_pass / (n_baffles + 1))``
      with assumption ID ``HT-09``.
    - Fallback to the effectiveness route for ``U_act`` when LMTD/F is
      unavailable is deferred to Phase 5.
    """
    geom_flags = geom.geometry_check()
    approach_flags = check_terminal_approach(
        op.t_hot_in, op.t_hot_out, op.t_cold_in, op.t_cold_out
    )

    if approach_flags:
        agg_flags = _dedupe_flags(approach_flags, geom_flags)
        return PerformanceResult(
            q_cold=_nan_result("W", "sensible_duty", approach_flags),
            q_hot=_nan_result("W", "sensible_duty", approach_flags),
            balance_error_pct=_nan_result("%", "energy_balance_relative_percent", approach_flags),
            lmtd=_nan_result("K", "lmtd_counter", approach_flags),
            f_factor=_nan_result("-", "tema_1_2_f_factor", approach_flags),
            u_act=_nan_result("W/(m2·K)", "actual_u_from_lmtd", approach_flags),
            effectiveness=_nan_result(
                "-", "effectiveness_ntu_1shell_even_tube_passes", approach_flags
            ),
            epsilon_check_q=_nan_result("W", "effectiveness_heat_rate", approach_flags),
            h_tube=_nan_result("W/(m2·K)", "tube_h_skipped", approach_flags),
            h_shell=_nan_result("W/(m2·K)", "kern_shell_side", approach_flags),
            u_clean_phys=_nan_result("W/(m2·K)", "clean_u_outside_basis", approach_flags),
            rf_phys=_nan_result(
                "m2·K/W", "fouling_resistance_difference_uncalibrated", approach_flags
            ),
            flags=agg_flags,
        )

    q_cold = sensible_duty(op.m_cold, op.cp_cold, op.t_cold_in, op.t_cold_out)
    q_hot_signed = sensible_duty(op.m_hot, op.cp_hot, op.t_hot_in, op.t_hot_out)
    q_hot = CalcResult(
        value=-q_hot_signed.value,
        unit=q_hot_signed.unit,
        uncertainty=q_hot_signed.uncertainty,
        flags=q_hot_signed.flags,
        assumption_ids=q_hot_signed.assumption_ids,
        method=q_hot_signed.method,
    )
    balance_err = energy_balance_error(q_hot.value, q_cold.value)

    m_per_tube = op.m_cold / geom.n_tubes_per_pass
    area_o = geom.area_outside_computed

    lmtd_res = lmtd_counter(op.t_hot_in, op.t_hot_out, op.t_cold_in, op.t_cold_out)
    f_res = f_factor_1_2(op.t_hot_in, op.t_hot_out, op.t_cold_in, op.t_cold_out)
    f_flags = f_factor_status(f_res.value)
    if f_flags:
        for flag in f_flags:
            f_res = f_res.with_flag(flag)

    extra_flags: list[str] = []
    lmtd_unavailable = (
        math.isnan(lmtd_res.value)
        or math.isnan(f_res.value)
        or "temperature_cross_penalty" in f_flags
    )

    if lmtd_unavailable:
        extra_flags.append("lmtd_route_unavailable")
        u_act = _nan_result("W/(m2·K)", "actual_u_from_lmtd", ("lmtd_route_unavailable",))
        eps_res = _nan_result(
            "-", "effectiveness_ntu_1shell_even_tube_passes", ("lmtd_route_unavailable",)
        )
        eps_q_res = _nan_result("W", "effectiveness_heat_rate", ("lmtd_route_unavailable",))
    else:
        u_act = actual_u_from_duty(q_cold.value, area_o, f_res.value, lmtd_res.value)
        c_cold = op.m_cold * op.cp_cold
        c_hot = op.m_hot * op.cp_hot
        c_min = min(c_cold, c_hot)
        c_max = max(c_cold, c_hot)
        cr = c_min / c_max
        ntu_res = ntu(u_act.value, area_o, c_min)
        eps_res = effectiveness_1shell(ntu_res.value, cr)
        eps_q_res = heat_rate_from_effectiveness(eps_res.value, c_min, op.t_hot_in, op.t_cold_in)
        extra_flags.extend(consistency_check(q_cold.value, eps_q_res.value))

    h_tube_res = tube_h(
        m_dot_per_tube=m_per_tube,
        d_inner=geom.d_inner,
        k=op.k_cold,
        cp=op.cp_cold,
        mu_bulk=op.mu_cold_bulk,
        mu_wall=op.mu_cold_wall,
        length=geom.tube_length_per_pass,
    )

    if geom.pitch_layout == "triangular":
        d_equiv = equivalent_diameter_triangular(geom.shell_pitch, geom.d_outer)
    else:
        d_equiv = equivalent_diameter_square(geom.shell_pitch, geom.d_outer)

    baffle_spacing = geom.tube_length_per_pass / (geom.n_baffles + 1)
    shell_flow_area = (
        geom.shell_diameter
        * ((geom.shell_pitch - geom.d_outer) / geom.shell_pitch)
        * baffle_spacing
    )
    g_shell = op.m_hot / shell_flow_area
    h_shell_res = shell_h(
        g_shell=g_shell,
        d_equiv=d_equiv,
        mu=op.mu_hot_bulk,
        cp=op.cp_hot,
        k=op.k_hot,
        mu_ratio=op.mu_hot_bulk / op.mu_hot_wall,
    )
    h_shell_res = CalcResult(
        value=h_shell_res.value,
        unit=h_shell_res.unit,
        uncertainty=h_shell_res.uncertainty,
        flags=h_shell_res.flags,
        assumption_ids=(*h_shell_res.assumption_ids, "HT-09"),
        method=h_shell_res.method,
    )

    if math.isfinite(h_shell_res.value) and math.isfinite(h_tube_res.value):
        u_clean_phys = clean_u_outside(
            h_out=h_shell_res.value,
            h_in=h_tube_res.value,
            d_outer=geom.d_outer,
            d_inner=geom.d_inner,
            k_wall=geom.k_wall,
        )
    else:
        u_clean_phys = _nan_result("W/(m2·K)", "clean_u_outside_basis", ("invalid",))

    if math.isfinite(u_act.value) and math.isfinite(u_clean_phys.value):
        rf_raw = fouling_resistance(u_act.value, u_clean_phys.value)
        rf_phys = CalcResult(
            value=rf_raw.value,
            unit=rf_raw.unit,
            uncertainty=rf_raw.uncertainty,
            flags=rf_raw.flags,
            assumption_ids=rf_raw.assumption_ids,
            method=f"{rf_raw.method}_uncalibrated",
        )
    else:
        rf_phys = _nan_result(
            "m2·K/W",
            "fouling_resistance_difference_uncalibrated",
            ("invalid",),
        )

    agg_flags = _dedupe_flags(
        geom_flags,
        tuple(extra_flags),
        q_cold.flags,
        q_hot.flags,
        balance_err.flags,
        lmtd_res.flags,
        f_res.flags,
        u_act.flags,
        eps_res.flags,
        eps_q_res.flags,
        h_tube_res.flags,
        h_shell_res.flags,
        u_clean_phys.flags,
        rf_phys.flags,
    )

    return PerformanceResult(
        q_cold=q_cold,
        q_hot=q_hot,
        balance_error_pct=balance_err,
        lmtd=lmtd_res,
        f_factor=f_res,
        u_act=u_act,
        effectiveness=eps_res,
        epsilon_check_q=eps_q_res,
        h_tube=h_tube_res,
        h_shell=h_shell_res,
        u_clean_phys=u_clean_phys,
        rf_phys=rf_phys,
        flags=agg_flags,
    )
