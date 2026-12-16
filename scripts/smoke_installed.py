"""Smoke-test an installed Q-Cog package exactly as `pip install qcog` gives it.

Run from the repository root after installing the package, or from any directory
with the package installed. It deliberately does not add ``src`` to ``sys.path``.
"""

from pathlib import Path

import qcog
from qcog import get_model
from qcog.report import write_model_report
from qcog.viz import savefig

print(f"qcog {qcog.__version__}: {len(qcog.list_models())} models")

# One model, run exactly (deterministic, no shots, no network).
model = get_model("question-order")
result = model.run()

print("\n" + result.summary)
for row in result.classical_comparison:
    print(f"  {row['metric']}: model {row['model']:.3f} vs classical {row['baseline']:.3f}")
print(" ", result.classical["verdict"])

# Every parameter is a dial; unsharp questions lose the order effect entirely.
print("\nsharpness 0.5:", model.run(sharpness=0.5).summary)

# Figures in the library's own accessible style, and a self-contained HTML report.
out = Path("out/example")
out.mkdir(parents=True, exist_ok=True)
for name, figure in model.figures(result).items():
    safe = "".join(character if character.isalnum() else "_" for character in name).strip("_")
    savefig(figure, out / f"{safe}.png")
print("\nreport:", write_model_report(model, result, out, save_figures=False))
print("figures:", sorted(path.name for path in out.glob("*.png")))