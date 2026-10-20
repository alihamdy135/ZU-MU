import ast
import json
from pathlib import Path
import sys

path = Path(__file__).with_name("egg-zu-v2-full-kaggle.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))
errors = []
code_count = 0
for i, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        code_count += 1
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as exc:
            errors.append((i, str(exc)))
outputs_cleared = all(
    not cell.get("outputs") and cell.get("execution_count") is None
    for cell in notebook["cells"] if cell["cell_type"] == "code"
)
all_source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
markers = ["class TextProjection", "loss_corruption", "loss_evidence", "counterfactual_support_diagnostic",
           "lr_grid", "train_seeds", "results_summary.csv"]
print({
    "notebook": str(path),
    "json_valid": True,
    "cell_count": len(notebook["cells"]),
    "code_cell_count": code_count,
    "code_syntax_errors": errors,
    "outputs_cleared": outputs_cleared,
    "kaggle_data_sources": notebook.get("metadata", {}).get("kaggle", {}).get("dataSources", []),
    "required_v2_markers_present": {marker: marker in all_source for marker in markers},
})
sys.exit(bool(errors) or not outputs_cleared or not all(marker in all_source for marker in markers))
