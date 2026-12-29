"""Shared typed calculation result container for RefineGuard engineering models."""

from __future__ import annotations

from dataclasses import dataclass

_INVALID_FLAGS: frozenset[str] = frozenset(
    {"invalid", "unsupported_regime", "temperature_cross", "nan"}
)


@dataclass(frozen=True)
class CalcResult:
    """Immutable container for a calculated engineering quantity.

    Attributes
    ----------
    value : float
        Calculated numerical value in SI units (unless explicitly noted).
    unit : str
        Physical unit string (e.g. ``"W"``, ``"K"``, ``"W/(m2·K)"``).
    uncertainty : float | None, optional
        1-sigma uncertainty in the same unit as ``value``, or ``None`` if not computed.
    flags : tuple[str, ...], optional
        Machine-readable status or warning codes (e.g. ``("temperature_cross",)``).
    assumption_ids : tuple[str, ...], optional
        Identifiers linking to ``docs/assumptions_register.md`` (e.g. ``("HT-01",)``).
    method : str, optional
        Name of the correlation or equation used to compute ``value``.
    """

    value: float
    unit: str
    uncertainty: float | None = None
    flags: tuple[str, ...] = ()
    assumption_ids: tuple[str, ...] = ()
    method: str = ""

    def with_flag(self, flag: str) -> CalcResult:
        """Return a new ``CalcResult`` with ``flag`` appended.

        Parameters
        ----------
        flag : str
            Machine-readable flag string to append.

        Returns
        -------
        CalcResult
            A new instance containing the existing fields and the appended flag.
        """
        return CalcResult(
            value=self.value,
            unit=self.unit,
            uncertainty=self.uncertainty,
            flags=(*self.flags, flag),
            assumption_ids=self.assumption_ids,
            method=self.method,
        )

    def is_valid(self) -> bool:
        """Check whether the result carries no invalidating status flags.

        Returns
        -------
        bool
            ``False`` if any flag in ``{"invalid", "unsupported_regime",
            "temperature_cross", "nan"}`` is present; ``True`` otherwise.
        """
        return _INVALID_FLAGS.isdisjoint(self.flags)
