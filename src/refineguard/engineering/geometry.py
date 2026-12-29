"""Shared exchanger geometry helpers used by physics and configuration layers."""

from __future__ import annotations

from refineguard.engineering.units import require_positive


def shell_flow_area(shell_diameter: float, pitch: float, d_outer: float) -> float:
    """Compute a simplified shell-side cross-flow area (assumption HT-09).

    Formula
    -------
    ``clearance = ((pitch - d_outer) / pitch) * shell_diameter``
    ``A_s = clearance * shell_diameter / 2``

    Warning
    -------
    This flow area is an approximation. It does not use baffle spacing or the
    full bundle geometry. The Kern bundle cross-flow area
    (``D_s * baffle_spacing * clearance_fraction``) should be used when baffle
    geometry is available; this simplified estimate is replaced by the full
    Kern bundle geometry in a later prompt.

    Parameters
    ----------
    shell_diameter : float
        Shell inner diameter in m. Must be positive and finite.
    pitch : float
        Tube pitch in m. Must satisfy ``pitch > d_outer``.
    d_outer : float
        Tube outer diameter in m. Must be positive and finite.

    Returns
    -------
    float
        Simplified shell cross-flow area in m².

    Raises
    ------
    ValueError
        If any input is non-finite or non-positive, or ``pitch <= d_outer``.
    """
    require_positive("shell_diameter", shell_diameter)
    require_positive("pitch", pitch)
    require_positive("d_outer", d_outer)
    if pitch <= d_outer:
        raise ValueError(f"pitch must be > d_outer, got pitch={pitch!r}, d_outer={d_outer!r}")

    clearance = ((pitch - d_outer) / pitch) * shell_diameter
    return clearance * shell_diameter / 2.0
