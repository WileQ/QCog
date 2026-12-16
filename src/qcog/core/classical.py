"""Classical baselines.

Every Q-Cog model reports what a *classical* account of the same situation
predicts, for two reasons.  First, it is the honest way to present a quantum
model: if the classical account fits just as well, say so.  Second, the
difference between the two is what "quantum" means quantitatively here - usually
an interference term or a failure of the law of total probability.

The baselines are deliberately simple and well documented so that a reader can
reproduce any of them with pen and paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "law_of_total_probability",
    "LTPReport",
    "markov_joint",
    "sample_space_joint",
    "ClassicalConjunction",
    "de_groot_step",
    "bounded_confidence_step",
    "ClassicalPrisonersDilemma",
    "condorcet_jury_probability",
    "bayesian_cascade",
    "ClassicalBaseline",
    "symmetric_mixed_equilibrium",
]


@dataclass
class LTPReport:
    """Result of the law-of-total-probability test for one question.

    ``indirect`` is the prediction a classical, order-free account makes for the
    marginal of the first question, given the conditional structure observed when
    the other question is asked first.  A nonzero ``violation`` is the standard
    signature of question-order effects.
    """

    question: str
    outcome: str
    direct: float
    indirect: float
    conditional_on: str

    @property
    def violation(self) -> float:
        """``direct - indirect``; zero for any classical model."""
        return float(self.direct - self.indirect)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "outcome": self.outcome,
            "direct": round(self.direct, 8),
            "indirect": round(self.indirect, 8),
            "violation": round(self.violation, 8),
            "conditional_on": self.conditional_on,
        }

    def summary(self) -> str:
        return (
            f"p({self.question}={self.outcome}) measured directly = {self.direct:.4f}, "
            f"but computed from the other order = {self.indirect:.4f} "
            f"(violation {self.violation:+.4f})"
        )


def law_of_total_probability(
    question: str,
    outcome: str,
    direct: float,
    other_marginal: Mapping[str, float],
    conditional: Mapping[str, Mapping[str, float]],
    conditional_on: str = "other question",
) -> LTPReport:
    """Compare a directly measured marginal with the classical prediction.

    Parameters
    ----------
    direct:
        ``p(question = outcome)`` measured when ``question`` is asked first.
    other_marginal:
        Marginal of the other question in the *reversed* order.
    conditional:
        ``p(question = outcome | other = value)`` from the reversed order.
    """
    indirect = float(
        sum(
            other_marginal[value] * conditional[value].get(outcome, 0.0)
            for value in other_marginal
        )
    )
    return LTPReport(question, outcome, float(direct), indirect, conditional_on)


def markov_joint(
    first_marginal: Mapping[str, float], conditional: Mapping[str, Mapping[str, float]]
) -> dict[tuple[str, str], float]:
    """Classical joint distribution ``p(a, b) = p(a) p(b | a)``."""
    joint: dict[tuple[str, str], float] = {}
    for a, p_a in first_marginal.items():
        for b, p_b in conditional.get(a, {}).items():
            joint[(a, b)] = float(p_a) * float(p_b)
    return joint


def sample_space_joint(marginal: Mapping[str, float]) -> dict[tuple[str, str], float]:
    """A *classical* joint for two questions with the given identical marginals.

    In a classical model the two questions are answered from a single sample
    space, so the marginal of the first question cannot depend on whether it was
    asked first or second.  This function makes that constraint explicit, and its
    disagreement with the simulated data is what :func:`qcog.analysis.order_effect`
    reports as the order effect.
    """
    outcomes = list(marginal)
    joint: dict[tuple[str, str], float] = {}
    for left in outcomes:
        for right in outcomes:
            joint[(left, right)] = float(marginal[left] * marginal[right])
    return joint


@dataclass
class ClassicalConjunction:
    """The classical bound violated by the conjunction fallacy.

    ``p(A and B) <= min(p(A), p(B))`` holds in every Kolmogorov probability
    space.  A model that predicts otherwise is not classical - whether it is
    quantum is a separate question.
    """

    name: str = "classical conjunction bound"

    def bound(self, p_first: float, p_second: float) -> float:
        return float(min(p_first, p_second))

    def is_violated(self, p_conjunction: float, p_first: float, p_second: float, tol: float = 0.0) -> bool:
        return bool(p_conjunction - self.bound(p_first, p_second) > tol)

    def to_dict(self, p_conjunction: float, p_first: float, p_second: float) -> dict:
        bound = self.bound(p_first, p_second)
        return {
            "model": self.name,
            "p_conjunction": round(float(p_conjunction), 6),
            "classical_bound": round(bound, 6),
            "excess": round(float(p_conjunction) - bound, 6),
            "violated": self.is_violated(p_conjunction, p_first, p_second),
        }


def de_groot_step(opinions: np.ndarray, adjacency: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """One step of DeGroot learning: every agent averages its neighbours' opinions.

    The classical reference model for opinion dynamics: opinions converge to the
    same value on a connected graph, so the final spread measures consensus.
    """
    opinions = np.asarray(opinions, dtype=float)
    adjacency = np.asarray(adjacency, dtype=float)
    if weights is not None:
        adjacency = adjacency * np.asarray(weights, dtype=float)
    row_sums = adjacency.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return adjacency @ opinions / row_sums.ravel()


def bounded_confidence_step(opinions: np.ndarray, epsilon: float = 0.3, adjacency: np.ndarray | None = None) -> np.ndarray:
    """Hegselmann-Krause bounded-confidence update.

    Agents only listen to other agents whose opinion is within ``epsilon``.  It is
    the standard classical model of polarisation: clusters form whose size
    depends on the confidence bound.
    """
    opinions = np.asarray(opinions, dtype=float)
    count = opinions.size
    updated = np.zeros_like(opinions)
    for index in range(count):
        close = np.abs(opinions - opinions[index]) <= epsilon
        if adjacency is not None:
            close &= np.asarray(adjacency, dtype=float)[index] > 0
        close[index] = True
        updated[index] = opinions[close].mean()
    return updated


@dataclass
class ClassicalPrisonersDilemma:
    """The classical prisoner's dilemma, used as the baseline for the quantum version.

    Payoff matrix (player, opponent): ``(C, C) = 3``, ``(D, D) = 1``,
    ``(D, C) = 5``, ``(C, D) = 0``.  Defection is the unique Nash equilibrium,
    with payoff ``1`` each, whereas cooperating would give ``3`` each.
    """

    temptation: float = 5.0
    reward: float = 3.0
    punishment: float = 1.0
    sucker: float = 0.0

    name: str = "classical prisoner's dilemma"

    def payoffs(self, strategy_first: str, strategy_second: str) -> tuple[float, float]:
        """Payoffs ``(first, second)`` for the two pure strategies ``"C"``/``"D"``."""
        table = {
            ("C", "C"): (self.reward, self.reward),
            ("D", "D"): (self.punishment, self.punishment),
            ("D", "C"): (self.temptation, self.sucker),
            ("C", "D"): (self.sucker, self.temptation),
        }
        key = (strategy_first.upper(), strategy_second.upper())
        if key not in table:
            raise ValueError(f"unknown strategy profile {key}")
        return table[key]

    def payoff_matrix(self) -> np.ndarray:
        """``(2, 2)`` payoff matrix for the row player (``C`` then ``D``)."""
        return np.array(
            [
                [self.reward, self.sucker],
                [self.temptation, self.punishment],
            ],
            dtype=float,
        )

    def nash_equilibrium(self) -> dict:
        """The classical mixed-strategy analysis: mutual defection is dominant."""
        return {
            "strategies": ("C", "D"),
            "pure_nash": ("D", "D"),
            "payoffs": {"D": self.punishment, "C": self.reward},
            "cooperation": 0.0,
            "comment": (
                "Any mixture with positive defection probability weakly dominates cooperation, "
                "so mutual defection is the unique Nash equilibrium."
            ),
        }

    def to_dict(self) -> dict:
        return {
            "model": self.name,
            "payoff_matrix": self.payoff_matrix().tolist(),
            "nash_equilibrium": self.nash_equilibrium(),
        }


def condorcet_jury_probability(individual_accuracy: float, jurors: int) -> float:
    """Probability a majority of independent voters is correct.

    The classical aggregation baseline used by the collective-judgement model.  A
    *majority* means strictly more than half, so an even-sized group that splits evenly
    has no majority and scores as incorrect - the same convention the quantum model
    uses, which is what makes the two numbers comparable.
    """
    if not 0.0 <= individual_accuracy <= 1.0:
        raise ValueError("individual_accuracy must lie in [0, 1]")
    if jurors <= 0:
        raise ValueError("jurors must be a positive integer")
    from math import comb

    total = 0.0
    for correct in range(jurors // 2 + 1, jurors + 1):
        total += comb(jurors, correct) * individual_accuracy ** correct * (1 - individual_accuracy) ** (
            jurors - correct
        )
    return float(total)


def _bayesian_action(weights: Sequence[float], signal_bit: int, accuracy: float) -> int:
    """Action chosen by a rational Bayesian agent with the given posterior weights."""
    signal_likelihood = accuracy if signal_bit == 0 else 1.0 - accuracy
    first_score = weights[0] * signal_likelihood
    second_score = weights[1] * (1.0 - signal_likelihood)
    if abs(first_score - second_score) <= 1e-15:
        return signal_bit  # at exact indifference the agent follows its private signal
    return 0 if first_score > second_score else 1


def bayesian_cascade(
    private_signal_accuracy: float,
    decisions: Sequence[str],
    signal: str,
    labels: Sequence[str] = ("A", "B"),
    *,
    tremble: float = 0.05,
) -> dict:
    """Classical Bayesian social learning from an observed decision history.

    Each agent receives a private signal with the stated accuracy, combines it with the
    posterior implied by prior decisions, and chooses the posterior-preferred action
    (following the private signal at an exact tie). A small ``tremble`` probability of a
    non-optimal action keeps every history well-defined, as in a noisy rational-agent
    model. The returned ``posterior`` is the probability of the true state named by
    ``signal`` after the observed decisions. ``cascade_broken_by_private_signal`` is
    True when the next agent's two possible private signals would lead to different
    optimal actions.
    """
    if not 0.0 < private_signal_accuracy < 1.0:
        raise ValueError("private_signal_accuracy must lie strictly between 0 and 1")
    if not 0.0 <= tremble < 0.5:
        raise ValueError("tremble must lie in [0, 0.5)")
    if len(labels) != 2 or labels[0] == labels[1]:
        raise ValueError("labels must contain two distinct action labels")
    first_label, second_label = labels
    label_index = {first_label: 0, second_label: 1}
    if signal not in label_index:
        raise ValueError(f"signal {signal!r} must be one of the labels {list(labels)}")
    unknown = [decision for decision in decisions if decision not in label_index]
    if unknown:
        raise ValueError(f"unknown decision label(s) {unknown}; expected {list(labels)}")

    # Unnormalised likelihoods P(observed decisions | true state) under the rational
    # Bayesian policy. Normalising after each observed action keeps the recursion stable.
    weights = [0.5, 0.5]
    for decision in decisions:
        target = label_index[decision]
        policy = [
            _bayesian_action(weights, signal_bit, private_signal_accuracy)
            for signal_bit in (0, 1)
        ]
        updated = [0.0, 0.0]
        for true_state in (0, 1):
            for signal_bit in (0, 1):
                signal_likelihood = (
                    private_signal_accuracy
                    if signal_bit == true_state
                    else 1.0 - private_signal_accuracy
                )
                action_likelihood = (1.0 - tremble) if policy[signal_bit] == target else tremble
                updated[true_state] += weights[true_state] * signal_likelihood * action_likelihood
        total = sum(updated)
        if total <= 0.0:
            raise ValueError("the observed decision history has zero probability under this model")
        weights = [value / total for value in updated]

    next_actions = [
        _bayesian_action(weights, signal_bit, private_signal_accuracy)
        for signal_bit in (0, 1)
    ]
    private_signal_matters = next_actions[0] != next_actions[1]
    counts_first = sum(1 for decision in decisions if decision == first_label)
    return {
        "posterior": float(weights[label_index[signal]]),
        "cascade_broken_by_private_signal": bool(private_signal_matters),
        "in_cascade": bool(not private_signal_matters),
        "decision_counts": {first_label: counts_first, second_label: len(decisions) - counts_first},
    }

def symmetric_mixed_equilibrium(payoff_matrix) -> dict:
    """Symmetric mixed-strategy equilibrium of a two-by-two symmetric game.

    With payoffs ``[[R, S], [T, P]]`` (row = own move, cooperate first), a symmetric
    mixture that plays the first action with probability ``q`` makes the opponent
    indifferent when ``q (R - T - S + P) = P - S``.  Returns the equilibrium
    probability, the value of the game for both players and the payoff-dominant
    pure profile, which is what the quantum models are compared against.
    """
    matrix = np.asarray(payoff_matrix, dtype=float)
    if matrix.shape != (2, 2):
        raise ValueError("the payoff matrix must be 2x2")
    reward, sucker, temptation, punishment = matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1]
    denominator = (reward - temptation) - (sucker - punishment)
    if abs(denominator) < 1e-12:
        probability = 0.0 if temptation > reward else 1.0
    else:
        probability = float(np.clip((punishment - sucker) / denominator, 0.0, 1.0))
    value = probability * (probability * reward + (1 - probability) * sucker) + (1 - probability) * (
        probability * temptation + (1 - probability) * punishment
    )
    return {
        "first action probability": probability,
        "value": float(value),
        "mutual first action": float(reward),
        "mutual second action": float(punishment),
        "cooperation probability": float(probability * probability),
    }


@dataclass
class ClassicalBaseline:
    """Container describing the classical account a model is compared against."""

    name: str
    description: str
    prediction: dict = field(default_factory=dict)
    references: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "prediction": {key: round(value, 8) if isinstance(value, float) else value
                           for key, value in self.prediction.items()},
            "references": list(self.references),
        }