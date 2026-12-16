"""Optional execution on IonQ backends through the official Qiskit provider.

Q-Cog is fully runnable on a free local simulator; this module exists because the
same circuits should be portable to IonQ without a rewrite. When mid-circuit
measurement is unavailable, the backend executes the deterministic prefix circuits
from :func:`qcog.circuits.builder.build_prefix_circuits` instead of pretending that
a single unmeasured circuit carries a joint distribution.

Usage
-----
>>> from qcog.backends import IonQBackend            # doctest: +SKIP
>>> backend = IonQBackend("ionq_simulator")          # doctest: +SKIP
>>> backend.available()                              # doctest: +SKIP
True
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from ..circuits.builder import build_sequence_circuit, circuit_statistics, decode_counts
from ..core.linalg import num_qubits_for_dim
from ..core.measurement import Measurement
from ..core.results import SequentialResult
from ..core.states import as_state

__all__ = ["IonQBackend", "ionq_available"]


def ionq_available() -> bool:
    """True when ``qiskit-ionq`` is installed and an API key is configured."""
    try:
        import qiskit_ionq  # noqa: F401
    except Exception:
        return False
    return bool(os.environ.get("IONQ_API_KEY"))


class IonQBackend:
    """Run a compiled interview on an IonQ simulator or QPU."""

    name = "ionq"
    description = "IonQ simulator or hardware via the qiskit-ionq provider"

    def __init__(self, backend_name: str = "ionq_simulator", token: str | None = None, **options) -> None:
        self.backend_name = backend_name
        self.token = token or os.environ.get("IONQ_API_KEY")
        self.options = options

    def available(self) -> bool:
        """Whether this backend can be constructed in the current environment."""
        try:
            import qiskit_ionq  # noqa: F401
        except Exception:
            return False
        return bool(self.token)

    def _provider_backend(self):
        if not self.available():
            raise RuntimeError(
                "IonQ backend unavailable: install the optional dependency with "
                '`pip install -e ".[ionq]"` and set the IONQ_API_KEY environment variable.'
            )
        from qiskit_ionq import IonQProvider

        return IonQProvider(self.token).get_backend(self.backend_name)

    def run(
        self,
        state,
        measurements: Sequence[Measurement],
        *,
        shots: int = 1024,
        seed: int | None = None,
        mid_circuit_measurement: bool = False,
        **metadata,
    ) -> SequentialResult:
        """Submit the compiled interview and decode the returned counts.

        With ``mid_circuit_measurement=False`` (the hardware-safe default), one
        deterministic prefix circuit is submitted per reachable answer prefix and the
        conditional distributions are combined into the sequential joint distribution.
        """
        if shots <= 0:
            raise ValueError("shots must be a positive integer")
        from qiskit import transpile

        from .aer import _assemble_prefix_result

        confidence = as_state(state)
        questions = list(measurements)
        if not questions:
            raise ValueError("at least one question is required")
        names = [question.name for question in questions]
        if len(set(names)) != len(names):
            raise ValueError(f"question names must be unique within one interview, got {names}")
        device = self._provider_backend()
        num_qubits = num_qubits_for_dim(confidence.dim)
        import time

        started = time.perf_counter()
        if mid_circuit_measurement:
            circuit = build_sequence_circuit(
                confidence, questions, mid_circuit_measurement=True
            )
            compiled = transpile(circuit, backend=device, optimization_level=3, seed_transpiler=seed)
            job = device.run(compiled, shots=shots)
            counts = job.result().get_counts()
            joint_counts = decode_counts(
                counts, questions, num_qubits, circuit.metadata.get("qcog_layout")
            )
            joint = {key: value / shots for key, value in joint_counts.items()}
            duration = time.perf_counter() - started
            return SequentialResult(
                order=tuple(question.name for question in questions),
                outcomes={question.name: tuple(question.outcomes) for question in questions},
                joint=joint,
                backend=f"ionq[{self.backend_name}]",
                shots=shots,
                seed=seed,
                counts=joint_counts,
                duration_seconds=duration,
                noise=None,
                metadata={
                    **metadata,
                    "circuit": circuit_statistics(compiled),
                    "ionq": True,
                    "backend_name": self.backend_name,
                    "mid_circuit_measurement": True,
                    "measurements": {question.name: question for question in questions},
                },
            )

        from ..circuits.builder import build_prefix_circuits

        circuits = build_prefix_circuits(confidence, questions, measure=True)
        conditionals: dict[tuple[str, ...], dict[str, float]] = {}
        source_statistics: list[dict] = []
        for prefix, circuit in circuits.items():
            compiled = transpile(circuit, backend=device, optimization_level=3, seed_transpiler=seed)
            raw_counts = device.run(compiled, shots=shots).result().get_counts()
            question = questions[len(prefix)]
            decoded = decode_counts(
                raw_counts, [question], num_qubits, circuit.metadata.get("qcog_layout")
            )
            conditionals[prefix] = {
                outcome: sum(count for key, count in decoded.items() if key == (outcome,)) / shots
                for outcome in question.outcomes
            }
            if len(source_statistics) < 8:
                source_statistics.append(circuit_statistics(compiled))
        duration = time.perf_counter() - started
        return _assemble_prefix_result(
            questions,
            conditionals,
            backend=f"ionq[{self.backend_name}]",
            shots=shots,
            seed=seed,
            duration=duration,
            metadata={
                **metadata,
                "ionq": True,
                "backend_name": self.backend_name,
                "mid_circuit_measurement": False,
                "num_prefix_circuits": len(circuits),
                "sources": source_statistics,
                "measurements": {question.name: question for question in questions},
            },
        )
