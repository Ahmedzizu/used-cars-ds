"""Export every Plotly chart stored in the executed notebooks as a PNG for the PDF report.

Run from the project root:  python scripts/export_report_figures.py
Charts are read from the notebook outputs (no retraining), named after the save_fig("...") call in their cell,
and written to reports/figures/png/<name>.png (needs `kaleido` + Google Chrome / Chromium).
"""
import json
import re
from pathlib import Path

import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "png"
OUT.mkdir(parents=True, exist_ok=True)
MIME = "application/vnd.plotly.v1+json"

count = 0
for nb_path in sorted((ROOT / "notebooks").rglob("*.ipynb")):
    nb = json.loads(nb_path.read_text())
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        names = re.findall(r'save_fig\(\s*fig\s*,\s*[f]?"([^"{]+)', src)
        figs = [o["data"][MIME] for o in cell.get("outputs", []) if MIME in o.get("data", {})]
        for j, spec in enumerate(figs):
            if names and j < len(names):
                name = names[j]
            elif names:
                name = f"{names[0]}_{j}"
            else:
                name = f"{nb_path.stem}_cell{i}_{j}"
            fig = pio.from_json(json.dumps(spec))
            fig.update_layout(template="plotly_white", font=dict(size=13))
            fig.write_image(OUT / f"{name}.png", width=1100, height=560, scale=2)
            count += 1
print(f"exported {count} charts to {OUT.relative_to(ROOT)}")
