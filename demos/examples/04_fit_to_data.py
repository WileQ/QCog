"""Fitting a model to observed response frequencies, and comparing with a baseline.

``python demos/examples/04_fit_to_data.py``

You have frequencies from a study, not a theory. The script fits the model's parameters to the
observed joint distribution, fits a classical alternative to the same numbers, and prints the
comparison: the workflow to use with real data in place of the illustrative file shipped here.
Look at how far the fitted parameters moved from their defaults, and at whether the fitted model
beats the classical one on the same data.

The data file used here is *illustrative synthetic data* shaped after the
qualitative pattern reported in the literature; see ``src/qcog/data/README.md``. Its purpose
is to demonstrate the fitting workflow, not to make an empirical claim. The file
stores overlapping summary frequencies, so it fits them by weighted least squares;
AIC/BIC require raw category counts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qcog import get_model  # noqa: E402
from qcog.core.fitting import compare_fits, fit  # noqa: E402
from qcog.core.params import ParamSpec  # noqa: E402

data_path = Path(__file__).resolve().parents[2] / "src" / "qcog" / "data" / "benchmarks.json"
bundle = json.loads(data_path.read_text(encoding="utf-8"))
dataset = bundle["question_order_illustrative"]

observed = dataset["frequencies"]
print(f"Dataset: {dataset['name']}")
print(f"Provenance: {dataset['provenance']}")
print(f"Responses: {len(observed)}")
print()

model = get_model("question-order")

# The quantum model, with its own two fittable angles.
quantum_fit = fit(lambda parameters: model.predict(parameters), observed, model.params)
print("Quantum model:", quantum_fit.summary())
print(quantum_fit.table().to_string(index=False))
print()

# A classical baseline: the two marginals are fitted, but the joint is forced to be
# a product, which is what a single classical probability space requires.
classical_specs = (
    ParamSpec("p_a", "float", 0.5, low=0.01, high=0.99, fittable=True),
    ParamSpec("p_b", "float", 0.5, low=0.01, high=0.99, fittable=True),
)


def classical_predict(parameters):
    p_a, p_b = parameters["p_a"], parameters["p_b"]
    return {
        "AB: p(A=yes)": p_a,
        "AB: p(B=yes)": p_b,
        "AB: p(B=yes|A=yes)": p_b,
        "AB: p(B=yes|A=no)": p_b,
        "BA: p(B=yes)": p_b,
        "BA: p(A=yes)": p_a,
        "BA: p(A=yes|B=yes)": p_a,
        "BA: p(A=yes|B=no)": p_a,
        "QQ: agreement AB": p_a * p_b + (1 - p_a) * (1 - p_b),
        "QQ: agreement BA": p_a * p_b + (1 - p_a) * (1 - p_b),
    }


classical_fit = fit(classical_predict, observed, classical_specs)
print("Classical baseline:", classical_fit.summary())
print()

comparison = compare_fits(quantum_fit, classical_fit)
print("Comparison:", comparison["verdict"])
print("RMSE (quantum):", round(quantum_fit.rmse, 4), " RMSE (classical):", round(classical_fit.rmse, 4))
print()
print("This illustrative file stores overlapping summary frequencies, so it does not")
print("supply raw category counts for AIC/BIC. The QQ equality - which involves no")
print("fitted parameter - is the sharper test of the two accounts.")