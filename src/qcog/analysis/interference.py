"""Where does a probability come from?  Classic versus interference terms.

For a projective first question ``A`` and a second question ``B`` the Born rule
splits into a path-diagonal part and off-diagonal interference:

    p(b) = sum_a p(a) p(b | a)   +   sum_{a != a'} <psi|P_a P_b P_a'|psi>
           \_____ direct ______/     \__________ interference ___________/

The first term is the law-of-total-probability value after the first question acts;
the second is the interference contribution. For an unsharp first question the
square-root POVM operators do not sum to the identity, so the unique pairwise
identity is not available. Q-Cog still reports the exact total Born probability
and the exact difference ``total - direct``; individual cross terms are returned
only when the first instrument is projective.

Q-Cog reports the split numerically and, with
:func:`qcog.viz.interference_decomposition_figure`, visually, because "the
phenomenon is caused by interference" is a much weaker statement than "the
interference term is -0.11 and accounts for the whole gap".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ..core.measurement import Measurement, POVM, ProjectiveMeasurement
from ..core.states import CognitiveState, as_state

__all__ = ["InterferenceReport", "interference_decomposition", "which_path_table"]


def _measurement_operators(measurement: Measurement) -> tuple[np.ndarray, ...]:
    if isinstance(measurement, POVM):
        return measurement.measurement_operators()
    return tuple(measurement.projectors)


def _effects(measurement: Measurement) -> tuple[np.ndarray, ...]:
    if isinstance(measurement, POVM):
        return tuple(measurement.effects)
    return tuple(measurement.projectors)


@dataclass
class InterferenceReport:
    """Classical and interference contributions to the second question's probabilities."""

    first: str
    second: str
    state_label: str
    totals: dict[str, float]
    direct: dict[str, float]
    interference: dict[str, float]
    cross_terms: dict[tuple[str, str, str], complex] = field(default_factory=dict)
    paths: dict[tuple[str, str], float] = field(default_factory=dict)

    def check(self, tol: float = 1e-9) -> bool:
        """True when ``direct + interference`` reproduces the total (a self-test)."""
        return all(
            abs(self.direct[outcome] + self.interference[outcome] - self.totals[outcome]) < tol
            for outcome in self.totals
        )

    @property
    def max_abs_interference(self) -> float:
        """Largest absolute interference contribution (a quick 'how quantum' number)."""
        return float(max((abs(value) for value in self.interference.values()), default=0.0))

    def relative_interference(self) -> dict[str, float]:
        """Interference as a fraction of the total probability, per outcome."""
        return {
            outcome: (self.interference[outcome] / self.totals[outcome] if self.totals[outcome] else 0.0)
            for outcome in self.totals
        }

    def to_dict(self) -> dict:
        return {
            "first": self.first,
            "second": self.second,
            "state": self.state_label,
            "totals": {key: round(value, 8) for key, value in self.totals.items()},
            "direct": {key: round(value, 8) for key, value in self.direct.items()},
            "interference": {key: round(value, 8) for key, value in self.interference.items()},
            "cross_terms": {
                "|".join(key): [round(float(np.real(value)), 8), round(float(np.imag(value)), 8)]
                for key, value in self.cross_terms.items()
            },
            "paths": {"|".join(key): round(value, 8) for key, value in self.paths.items()},
        }

    def summary(self) -> str:
        parts = []
        for outcome, total in self.totals.items():
            parts.append(
                f"{self.second}={outcome}: p={total:.4f} = direct {self.direct[outcome]:.4f} "
                f"+ interference {self.interference[outcome]:+.4f}"
            )
        return "; ".join(parts)


def interference_decomposition(state, first: Measurement, second: Measurement) -> InterferenceReport:
    """Split ``p(second)`` into classical and interference contributions.

    Works for projective and unsharp (POVM) questions.  For a pure state the
    individual complex cross terms are returned as well, which is what the phasor
    visualisation uses.
    """
    confidence: CognitiveState = as_state(state)
    first_operators = _measurement_operators(first)
    second_effects = _effects(second)
    rho = confidence.density
    direct: dict[str, float] = {}
    interference: dict[str, float] = {}
    totals: dict[str, float] = {}
    paths: dict[tuple[str, str], float] = {}
    cross: dict[tuple[str, str, str], complex] = {}
    # Individual cross terms are unique when the first instrument is a projective
    # measurement (sum_i M_i = I). A general POVM's square-root operators do not
    # sum to identity, so only the projective case gets pairwise cross terms.
    projective_first = bool(np.allclose(sum(first_operators), np.eye(confidence.dim), atol=1e-9))
    for outcome_index, outcome in enumerate(second.outcomes):
        effect = second_effects[outcome_index]
        diagonal = 0.0
        for index, operator in enumerate(first_operators):
            contribution = float(np.real(np.trace(effect @ operator @ rho @ operator.conj().T)))
            diagonal += contribution
            paths[(first.outcomes[index], outcome)] = contribution
        total = max(float(np.real(np.trace(effect @ rho))), 0.0)
        direct[outcome] = diagonal
        totals[outcome] = total
        interference[outcome] = total - diagonal
        if projective_first:
            for left in range(len(first_operators)):
                for right in range(left + 1, len(first_operators)):
                    value = complex(
                        np.trace(
                            effect
                            @ first_operators[left]
                            @ rho
                            @ first_operators[right].conj().T
                        )
                    )
                    cross[(first.outcomes[left], first.outcomes[right], outcome)] = value
    return InterferenceReport(
        first=first.name,
        second=second.name,
        state_label=confidence.label,
        totals=totals,
        direct=direct,
        interference=interference,
        cross_terms=cross,
        paths=paths,
    )


def which_path_table(report: InterferenceReport) -> list[dict]:
    """Tidy rows for the "which path" contribution table."""
    return [
        {
            "first_outcome": first_outcome,
            "second_outcome": second_outcome,
            "direct_contribution": round(value, 8),
        }
        for (first_outcome, second_outcome), value in sorted(report.paths.items())
    ]