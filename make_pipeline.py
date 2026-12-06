import ast, nbformat, re
nb = nbformat.read("Notebook/Team_20_project_EN.ipynb", as_version=4)
cells = [c.source for c in nb.cells if c.cell_type == "code"]
out = []
for i, src in enumerate(cells):
    tree = ast.parse(src)
    lines = src.split("\n")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        node = tree.body[-1]
        call = node.value
        is_side = isinstance(call, ast.Call) and (
            (isinstance(call.func, ast.Name) and call.func.id in ("print",)) or
            (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "plt"))
        if not is_side:
            expr = "\n".join(lines[node.lineno - 1: node.end_lineno])
            lines = lines[: node.lineno - 1] + [f"_show({expr}, 'table_{i:02d}')"] + lines[node.end_lineno:]
    src = "\n".join(lines)
    src = src.replace("plt.show()", "_save_figure()")
    out.append(f"# %% ---------------- notebook code cell {i} ----------------\n{src}\n")
body = "\n".join(out)

# --- patches for running headless on the HABS platform ---
body = body.replace("import matplotlib.pyplot as plt", "import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt", 1)
body = body.replace("N_WORKERS = 5", "N_WORKERS = int(os.environ.get('N_WORKERS', max(1, (os.cpu_count() or 2) - 1)))")
body = body.replace("N_CHECK = 20", "N_CHECK = int(os.environ.get('N_CHECK', '20'))")
for old in ["bdf.unlink(missing_ok=True)", "bdf.unlink()"]:
    body = body.replace(old, "_discard(bdf)")
assert "unlink" not in body, "unpatched unlink"

old_list = re.search(r"def list_recordings\(task\):\n(?:    .*\n|\n)*?    return recordings\n", body).group(0)
new_list = old_list.replace("def list_recordings(task):\n", "def list_recordings(task):\n    if LOCAL_CURATED is not None:\n        return _local_recordings(task)\n", 1)
body = body.replace(old_list, new_list)
old_dl = "def download(path):\n"
assert old_dl in body
body = body.replace(old_dl, "def download(path):\n    if LOCAL_CURATED is not None and (LOCAL_CURATED.parent / path).exists():\n        return LOCAL_CURATED.parent / path\n", 1)

header = '''"""Team 20 pipeline, generated from Notebook/Team_20_project_EN.ipynb (same code, same order).

Differences with the notebook, only so that it runs without a screen on the HABS platform:
  * figures are saved as PNG in FIG_DIR instead of shown; tables are printed and saved as CSV;
  * raw files are read from the local CURATED folder when it exists (never deleted), otherwise
    downloaded from Hugging Face as in the notebook;
  * MAX_CALIBRATION / MAX_VIDEO (environment) keep a fixed random subset of recordings so that
    the job fits in the platform time limit; 0 = all recordings (the notebook's full run).
Do not edit by hand: rerun tools/make_pipeline.py after changing the notebook.
"""
import os as _os
from pathlib import Path as _Path

OUT_DIR = _Path(_os.environ.get("TEAM20_OUT", "out")).resolve()
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
_curated = _os.environ.get("TEAM20_CURATED")
LOCAL_CURATED = _Path(_curated).resolve() if _curated and _Path(_curated).is_dir() else None
_figure_count = [0]


def _save_figure():
    import matplotlib.pyplot as _plt
    _figure_count[0] += 1
    _plt.savefig(FIG_DIR / f"figure_{_figure_count[0]:02d}.png", dpi=150, bbox_inches="tight")
    _plt.close("all")


def _show(obj, name):
    import pandas as _pd
    with _pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"\\n== {name} ==")
        print(obj)
    if isinstance(obj, (_pd.DataFrame, _pd.Series)):
        obj.to_csv(TABLE_DIR / f"{name}.csv")


def _discard(path):
    # delete only files we downloaded ourselves, never the platform's data
    path = _Path(path).resolve()
    if LOCAL_CURATED is None or LOCAL_CURATED not in path.parents:
        path.unlink(missing_ok=True)


def _subset(items, env_name):
    import numpy as _np
    n = int(_os.environ.get(env_name, "0"))
    items = sorted(items)
    if n <= 0 or n >= len(items):
        return items
    keep = _np.random.default_rng(0).choice(len(items), n, replace=False)
    return [items[k] for k in sorted(keep)]


def _local_recordings(task):
    found = set()
    for bdf in LOCAL_CURATED.glob(f"*/*_task-{task}_multimodal.bdf"):
        parts = bdf.name.split("_")
        found.add((parts[0], int(parts[1].split("-")[1])))
    return _subset(found, "MAX_CALIBRATION" if task == "artefact" else "MAX_VIDEO")

'''
open("team20_pipeline.py", "w").write(header + body)
