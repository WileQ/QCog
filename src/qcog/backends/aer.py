"""Execution on Qiskit Aer: the same model, compiled to a circuit and sampled.

Two things make this backend more than a re-implementation:

* the circuit is built from the *same* projectors the analytic backend uses, so
  agreement between the two is a genuine cross-check of both the basis-change
  compilation and the collapse semantics of mid-circuit measurement;
* it is the backend a hardware path uses: ``mid_circuit_measurement=True`` needs
  one circuit, while ``mid_circuit_measurement=False`` evaluates the deterministic
  branch (prefix) circuits that need no mid-circuit measurement or reset.
"""

from __future__ import annotations

import sys
import time
from typing import Mapping, Sequence

import numpy as np

from ..circuits.builder import build_sequence_circuit, circuit_statistics, decode_counts
from ..core.linalg import num_qubits_for_dim
from ..core.measurement import Measurement
from ..core.results import SequentialResult, StepRecord
from ..core.states import as_state

__all__ = [
    "AerBackend",
    "AerExactBackend",
    "aer_noise_model",
    "aer_simulator",
    "purge_modules",
    "AER_METHODS",
]

AER_METHODS = ("automatic", "statevector", "density_matrix", "matrix_product_state", "stabilizer")

#: Set when Aer cannot be loaded at all, so the failure can be reported clearly and only once.
_AER_IMPORT_ERROR: Exception | None = None


def aer_noise_model(kind: str = "depolarizing", strength: float = 0.02, num_qubits: int = 2):
    """Build a Qiskit Aer ``NoiseModel`` for one of the standard noise processes.

    This complements the Kraus-based decoherence in :mod:`qcog.core.instruments`: the Kraus
    path is exact and deterministic, while the Aer noise model samples device-like errors
    inside the simulator.
    """
    from qiskit_aer.noise import NoiseModel as AerNoiseModel
    from qiskit_aer.noise import depolarizing_error

    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must lie in [0, 1]")
    model = AerNoiseModel()
    if kind == "depolarizing":
        error = depolarizing_error(strength, 1)
        model.add_all_qubit_quantum_error(error, ["u", "u1", "u2", "u3", "rx", "ry", "rz", "h", "x"])
    elif kind == "readout":
        model.add_all_qubit_readout_error([[1 - strength, strength], [strength, 1 - strength]])
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown Aer noise kind {kind!r}; expected 'depolarizing' or 'readout'")
    return model


def purge_modules(prefix: str) -> list[str]:
    """Remove a partially imported package and its submodules from ``sys.modules``.

    A module whose import dies part-way leaves a broken entry behind, and every later
    ``import`` of it then fails for a reason that has nothing to do with the current call.
    Clearing it makes the retry a genuine fresh import.  Returned for tests and diagnostics.
    """
    removed = [name for name in list(sys.modules) if name == prefix or name.startswith(prefix + ".")]
    for name in removed:
        del sys.modules[name]
    return removed


def aer_simulator(**options):
    """Construct an ``AerSimulator``, recovering from a partial import and reporting clearly.

    Aer ships compiled extension modules that load on first use. Two failures happen in
    practice and both are recoverable:

    * a transient failure (a scanner reading the freshly written files, a momentary
      resource shortage) that succeeds on a retry;
    * an import that dies *part-way*, which leaves a half-initialised ``qiskit_aer`` in
      ``sys.modules``; every later ``import`` then re-uses that broken entry and keeps
      failing.  Purging the package's modules before retrying is what fixes that one.

    If the load genuinely cannot succeed, the error says what to install. The analytic
    backends (``exact`` and ``sampled``) work without Aer.
    """
    global _AER_IMPORT_ERROR
    last: Exception | None = None
    for attempt in range(3):
        try:
            from qiskit_aer import AerSimulator

            return AerSimulator(**options)
        except Exception as error:  # pragma: no cover - depends on the environment
            last = error
            purge_modules("qiskit_aer")
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
    _AER_IMPORT_ERROR = last
    raise RuntimeError(
        "Qiskit Aer could not be loaded "
        f"({type(last).__name__}: {last}). Install it with `pip install qiskit-aer`; the analytic "
        "backends ('exact' and 'sampled') work without it."
    ) from last


def _proportional_counts(probabilities: dict[tuple[str, ...], float], shots: int) -> dict[tuple[str, ...], int]:
    """Integer pseudo-counts summing to ``shots`` that preserve estimated probabilities."""
    total = sum(max(float(value), 0.0) for value in probabilities.values())
    if total <= 0:
        return {key: 0 for key in probabilities}
    scaled = {key: max(float(value), 0.0) / total * shots for key, value in probabilities.items()}
    counts = {key: int(np.floor(value)) for key, value in scaled.items()}
    remainder = int(shots - sum(counts.values()))
    for key in sorted(scaled, key=lambda item: scaled[item] - counts[item], reverse=True)[:remainder]:
        counts[key] += 1
    return counts


def _assemble_prefix_result(
    questions: Sequence[Measurement],
    conditionals: dict[tuple[str, ...], dict[str, float]],
    *,
    backend: str,
    shots: int,
    seed: int | None,
    duration: float,
    metadata: dict,
) -> SequentialResult:
    """Combine conditional distributions of prefix circuits into one joint result."""
    joint: dict[tuple[str, ...], float] = {(): 1.0}
    steps: list[StepRecord] = []
    for prefix in sorted(conditionals, key=len):
        question = questions[len(prefix)]
        conditional = {outcome: float(conditionals[prefix].get(outcome, 0.0)) for outcome in question.outcomes}
        steps.append(
            StepRecord(
                step=len(prefix),
                measurement=question.name,
                outcomes=tuple(question.outcomes),
                prefix=prefix,
                conditional=conditional,
            )
        )
        parent = float(joint.get(prefix, 0.0))
        for outcome, probability in conditional.items():
            joint[prefix + (outcome,)] = parent * max(probability, 0.0)
    joint_final = {key: value for key, value in joint.items() if len(key) == len(questions)}
    total = sum(joint_final.values())
    if total > 0:
        joint_final = {key: value / total for key, value in joint_final.items()}
    return SequentialResult(
        order=tuple(question.name for question in questions),
        outcomes={question.name: tuple(question.outcomes) for question in questions},
        joint=joint_final,
        steps=steps,
        states={},
        backend=backend,
        shots=shots,
        seed=seed,
        counts=_proportional_counts(joint_final, shots),
        duration_seconds=duration,
        metadata={**metadata, "prefix_circuits": True},
    )


class AerBackend:
    """Sample a compiled interview on Qiskit's Aer simulator."""

    name = "aer"
    description = "compiled Qiskit circuit executed on the Aer simulator"

    def __init__(self, method: str = "automatic", label: str | None = None, **options) -> None:
        if method not in AER_METHODS:
            raise ValueError(f"unknown Aer method {method!r}; expected one of {AER_METHODS}")
        self.method = method
        self.label = label or f"aer[{method}]"
        self.options = options

    def build_circuit(self, state, measurements: Sequence[Measurement], mid_circuit_measurement: bool = True):
        """The compiled circuit for this interview (public: also used by the report generator)."""
        return build_sequence_circuit(
            state, measurements, mid_circuit_measurement=mid_circuit_measurement
        )

    def run(
        self,
        state,
        measurements: Sequence[Measurement],
        *,
        shots: int = 4096,
        seed: int | None = None,
        mid_circuit_measurement: bool = True,
        aer_noise=None,
        method: str | None = None,
        noise: object | None = None,
        between_steps: Mapping | None = None,
        **metadata,
    ) -> SequentialResult:
        """Run the interview and return shot-based joint statistics.

        With ``mid_circuit_measurement=False`` the job is evaluated through one
        deterministic prefix circuit per reachable answer prefix. That uses no
        mid-circuit measurement or reset and reproduces the sequential collapse model.
        """
        if shots <= 0:
            raise ValueError("shots must be a positive integer")
        confidence = as_state(state)
        questions = list(measurements)
        if not questions:
            raise ValueError("at least one question is required")
        names = [question.name for question in questions]
        if len(set(names)) != len(names):
            raise ValueError(f"question names must be unique within one interview, got {names}")
        from qiskit import transpile

        choose = method or self.method
        simulator = aer_simulator(noise_model=aer_noise, method=choose, seed_simulator=seed)
        started = time.perf_counter()
        if mid_circuit_measurement:
            circuit = self.build_circuit(confidence, questions, mid_circuit_measurement=True)
            compiled = transpile(
                circuit, simulator, optimization_level=self.options.get("optimization_level", 1),
                seed_transpiler=seed,
            )
            counts = simulator.run(compiled, shots=shots, seed_simulator=seed).result().get_counts()
            duration = time.perf_counter() - started
            joint_counts = decode_counts(
                counts, questions, num_qubits_for_dim(confidence.dim), circuit.metadata.get("qcog_layout")
            )
            joint = {key: value / shots for key, value in joint_counts.items()}
            return SequentialResult(
                order=tuple(names),
                outcomes={question.name: tuple(question.outcomes) for question in questions},
                joint=joint,
                steps=_conditional_steps(questions, joint),
                states={},
                backend=self.label,
                shots=shots,
                seed=seed,
                counts=joint_counts,
                duration_seconds=duration,
                noise=metadata.pop("noise_description", None),
                metadata={
                    **metadata,
                    "circuit": circuit_statistics(circuit),
                    "compiled_circuit": circuit_statistics(compiled),
                    "circuit_object": compiled,
                    "method": choose,
                    "mid_circuit_measurement": True,
                    "aer": True,
                    "measurements": {question.name: question for question in questions},
                },
            )

        from ..circuits.builder import build_prefix_circuits

        circuits = build_prefix_circuits(confidence, questions, measure=True)
        conditionals: dict[tuple[str, ...], dict[str, float]] = {}
        source_statistics: list[dict] = []
        for index, (prefix, circuit) in enumerate(circuits.items()):
            prefix_seed = None if seed is None else int(seed) + index * 1000003
            compiled = transpile(
                circuit, simulator, optimization_level=self.options.get("optimization_level", 1),
                seed_transpiler=prefix_seed,
            )
            raw_counts = simulator.run(
                compiled, shots=shots, seed_simulator=prefix_seed
            ).result().get_counts()
            question = questions[len(prefix)]
            decoded = decode_counts(
                raw_counts, [question], num_qubits_for_dim(confidence.dim),
                circuit.metadata.get("qcog_layout"),
            )
            conditionals[prefix] = {
                outcome: sum(
                    count for key, count in decoded.items() if key == (outcome,)
                ) / shots
                for outcome in question.outcomes
            }
            if len(source_statistics) < 8:
                source_statistics.append(circuit_statistics(compiled))
        duration = time.perf_counter() - started
        return _assemble_prefix_result(
            questions,
            conditionals,
            backend=self.label,
            shots=shots,
            seed=seed,
            duration=duration,
            metadata={
                **metadata,
                "method": choose,
                "mid_circuit_measurement": False,
                "aer": True,
                "num_prefix_circuits": len(circuits),
                "sources": source_statistics,
                "measurements": {question.name: question for question in questions},
            },
        )


def _conditional_steps(questions: Sequence[Measurement], joint: Mapping[tuple[str, ...], float]) -> list[StepRecord]:
    """Recover the prefix-conditional distributions from joint shot statistics."""
    records: list[StepRecord] = []
    prefixes: list[tuple[str, ...]] = [()]
    for step, question in enumerate(questions):
        next_prefixes: list[tuple[str, ...]] = []
        for prefix in prefixes:
            mass = sum(
                value
                for key, value in joint.items()
                if key[:step] == prefix
            )
            conditional = {}
            for outcome in question.outcomes:
                target = prefix + (outcome,)
                branch = sum(value for key, value in joint.items() if key[: step + 1] == target)
                conditional[outcome] = float(branch / mass) if mass > 0 else float("nan")
                next_prefixes.append(target)
            records.append(
                StepRecord(
                    step=step,
                    measurement=question.name,
                    outcomes=tuple(question.outcomes),
                    prefix=prefix,
                    conditional=conditional,
                )
            )
        prefixes = [prefix for prefix in next_prefixes if prefix[: step + 1] in {k[: step + 1] for k in joint}]
    return records


class AerExactBackend:
    """Exact probabilities obtained from *compiled circuits* rather than projectors.

    For every answer prefix the backend builds the small prefix circuit of
    :func:`qcog.circuits.builder.build_prefix_circuit`, saves the statevector just
    before the measurement and reads the outcome populations off it.  The joint
    distribution is the product of those conditional distributions.

    This is the honest cross-check of the whole compilation chain: it exercises
    state preparation, the basis-change unitaries and the frame bookkeeping,
    while producing exact numbers that can be compared with the analytic
    backend to machine precision.  It also needs no mid-circuit measurement and
    no ``reset``, so it maps directly onto restricted hardware.
    """

    name = "aer_exact"
    description = "exact outcome probabilities read from the statevectors of compiled prefix circuits"

    def __init__(self, method: str = "statevector", **options) -> None:
        if method not in {"statevector", "density_matrix"}:
            raise ValueError("AerExactBackend supports method='statevector' or 'density_matrix'")
        self.method = method
        self.options = options

    def run(
        self,
        state,
        measurements: Sequence[Measurement],
        *,
        noise=None,
        between_steps=None,
        shots=None,
        seed=None,
        **metadata,
    ) -> SequentialResult:
        from qiskit import transpile

        from ..circuits.builder import build_prefix_circuits, outcome_populations

        if between_steps or (noise is not None and not getattr(noise, "is_trivial", True)):
            raise ValueError(
                "AerExactBackend evaluates the noiseless circuits; use backend='exact' for "
                "Kraus-level decoherence or backend='aer' for device-like noise."
            )
        confidence = as_state(state)
        questions = list(measurements)
        num_qubits = num_qubits_for_dim(confidence.dim)
        circuits = build_prefix_circuits(confidence, questions, measure=False)
        simulator = aer_simulator(method=self.method)
        started = time.perf_counter()
        conditionals: dict[tuple[str, ...], dict[str, float]] = {}
        for prefix, circuit in circuits.items():
            prepared = circuit.copy()
            prepared.save_statevector()
            compiled = transpile(prepared, simulator, optimization_level=1)
            statevector = np.asarray(simulator.run(compiled).result().get_statevector())
            question = questions[len(prefix)]
            conditionals[prefix] = outcome_populations(statevector, question)
        duration = time.perf_counter() - started
        joint: dict[tuple[str, ...], float] = {(): 1.0}
        for prefix in sorted(conditionals, key=len):
            parent = joint.get(prefix, 0.0)
            for outcome, probability in conditionals[prefix].items():
                joint[prefix + (outcome,)] = parent * probability
        joint_final = {
            key: value for key, value in joint.items() if len(key) == len(questions)
        }
        steps = [
            StepRecord(
                step=len(prefix),
                measurement=questions[len(prefix)].name,
                outcomes=tuple(questions[len(prefix)].outcomes),
                prefix=prefix,
                conditional=dict(values),
            )
            for prefix, values in conditionals.items()
        ]
        return SequentialResult(
            order=tuple(question.name for question in questions),
            outcomes={question.name: tuple(question.outcomes) for question in questions},
            joint=joint_final,
            steps=steps,
            states={},
            backend=self.name,
            shots=None,
            seed=seed,
            counts=None,
            duration_seconds=duration,
            noise=None,
            metadata={
                **metadata,
                "method": self.method,
                "num_prefix_circuits": len(circuits),
                "circuit": circuit_statistics(next(iter(circuits.values()))),
                "sources": [
                    circuit_statistics(circuit) for circuit in circuits.values()
                ][:8],
            },
        )
