"""HABS Neuro-AI Hackathon 2026 - Team 20 (biosignal preprocessing track).

"Not just noise": which artefacts contaminate the EEG during emotional videos, can we
recognise their type in unseen participants (Q1), and are they linked to the body's
reaction (skin conductance) and to self-rated arousal (Q2)?

This runs the same code as Notebook/Team_20_project_EN.ipynb (see team20_pipeline.py).
Because the platform job is limited in time, the default run uses all calibration blocks
(full Q1) and a fixed random sample of video recordings (Q2). The full numbers on all 596
video recordings are in the notebook. Change the sample with environment variables:
  MAX_CALIBRATION (default 0 = all), MAX_VIDEO (default 60), N_CHECK (default 5).

Usage: python process.py <data_dir> <out_dir>
"""
import contextlib
import os
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_curated(data_dir: Path):
    for candidate in (data_dir / "CURATED", data_dir):
        if any(candidate.glob("*/*_task-artefact_multimodal.bdf")):
            return candidate
    return None


def process(data_dir, out_dir) -> None:
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    curated = find_curated(data_dir)
    os.environ.setdefault("MAX_CALIBRATION", "0")
    os.environ.setdefault("MAX_VIDEO", "60")
    os.environ.setdefault("N_CHECK", "5")
    os.environ["TEAM20_OUT"] = str(out_dir)
    os.environ["HABS_DATA_DIR"] = str(out_dir / "work")   # per-recording results and caches
    if curated is not None:
        os.environ["TEAM20_CURATED"] = str(curated)
    sys.path.insert(0, str(HERE))
    start = time.time()
    with open(out_dir / "report.txt", "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        print(f"data: {curated or 'Hugging Face download'}  | MAX_CALIBRATION={os.environ['MAX_CALIBRATION']} "
              f"MAX_VIDEO={os.environ['MAX_VIDEO']} N_CHECK={os.environ['N_CHECK']}")
        runpy.run_path(str(HERE / "team20_pipeline.py"), run_name="team20")
        print(f"\nDone in {(time.time() - start) / 60:.1f} min. Figures: {out_dir / 'figures'}, tables: {out_dir / 'tables'}")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    process(sys.argv[1], sys.argv[2])
