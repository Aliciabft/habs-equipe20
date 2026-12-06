"""Team 20 pipeline, generated from Notebook/Team_20_project_EN.ipynb (same code, same order).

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
        print(f"\n== {name} ==")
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

# %% ---------------- notebook code cell 0 ----------------
import json
import os
import platform
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import skew, spearmanr, wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")
print(f"Python {platform.python_version()} · numpy {np.__version__} · pandas {pd.__version__} · "
      f"scipy {scipy.__version__} · scikit-learn {sklearn.__version__} · mne {mne.__version__}")

# %% ---------------- notebook code cell 1 ----------------
REPO = "HABSteam/multimodal-eeg-emotion"
SEED = 0

def find_data_dir():
    # look around the notebook for the folder that contains artefacts/ (per-recording CSVs or merged caches)
    if os.environ.get("HABS_DATA_DIR"):
        return Path(os.environ["HABS_DATA_DIR"]).resolve()
    here = Path.cwd().resolve()
    for start in [here, here.parent, here.parent.parent]:
        for folder, subfolders, _ in os.walk(start):
            depth = len(Path(folder).relative_to(start).parts)
            subfolders[:] = [s for s in subfolders if depth < 4 and s not in ("raw", "brut", ".git", "__pycache__")]
            artefacts = Path(folder) / "artefacts"
            if (artefacts / "calibration_all.pkl").exists() or any((artefacts / "calibration").glob("*.csv.gz")):
                return Path(folder)
    return here / "data"

DATA_DIR = find_data_dir()
print("Data folder:", DATA_DIR)
RAW_DIR = Path(os.environ.get("HABS_RAW_DIR", DATA_DIR / "raw"))
ART_DIR = DATA_DIR / "artefacts"
CALIBRATION_DIR = ART_DIR / "calibration"
VIDEO_DIR = ART_DIR / "videos"
BODY_DIR = ART_DIR / "body"
CHECK_DIR = ART_DIR / "check"
for d in (CALIBRATION_DIR, VIDEO_DIR, BODY_DIR, CHECK_DIR):
    d.mkdir(parents=True, exist_ok=True)

EXCLUDED_CHANNELS = ["T9", "T10"]
PASSBAND = (0.1, 100.0)
LINE_FREQ = 50.0
SFREQ = 250

WINDOW = 1.0
STEP = 0.5
REACTION_TIME = 1.0
VIDEO_DURATION = 10.0

RATIO_THRESHOLD = 3.0

REGIONS = {
    "front": ["Fp1", "Fp2", "AF7", "AF8", "AF3", "AF4"],
    "left": ["F7", "FT7", "T7", "TP7", "F9", "P9"],
    "right": ["F8", "FT8", "T8", "TP8", "F10", "P10"],
    "centre": ["Fz", "FC1", "FC2", "C1", "C2", "C3", "C4"],
    "back": ["O1", "O2", "POz", "PO3", "PO4", "PO7", "PO8", "Pz"],
}
TEMPORAL = ["T7", "T8", "FT7", "FT8", "TP7", "TP8"]

MEASURES = {
    "frontal_amplitude": "frontal amplitude (eyes)",
    "left_right_eyes": "left/right difference (eyes)",
    "temporal_fast": "temporal high frequency (jaw)",
    "frontal_fast": "frontal high frequency (face)",
    "slow_power": "very low frequency (head)",
    "left_right_slow": "slow left/right (turn)",
    "front_back_slow": "slow front/back (nod)",
}

# instruction texts are in French in the dataset metadata
INSTRUCTIONS = {
    "cligner des yeux": "blink",
    "deplacer les yeux de droite a gauche": "eyes left-right",
    "deplacer les yeux de haut en bas": "eyes up-down",
    "tourner la tete": "head turn",
    "incliner la tete": "head nod",
    "serrer la machoire": "jaw clench",
    "deglutir": "swallow",
}
ARTIFACT_TYPES = list(INSTRUCTIONS.values())

# emotion labels are in French in the dataset metadata
EMOTIONS = {"colere": "anger", "culpabilite": "guilt", "curiosite": "curiosity", "degout": "disgust",
            "excitation": "excitement", "joie": "joy", "neutre": "neutral", "peur": "fear",
            "relaxation": "relaxation", "sensualite": "sensuality", "surprise": "surprise", "tristesse": "sadness"}

N_WORKERS = int(os.environ.get('N_WORKERS', max(1, (os.cpu_count() or 2) - 1)))
HIGH_AROUSAL = 6
SCR_WINDOW = (1.0, 13.0)
SCR_MIN_AMPLITUDE = 0.05
SCR_PEAK_PROMINENCE = 0.01
N_CHECK = int(os.environ.get('N_CHECK', '20'))
MAX_LAG = 20

def fmt_p(p):
    # never print a p-value as 0
    return "< 1e-300" if p == 0 else f"{p:.2g}"

# %% ---------------- notebook code cell 2 ----------------
def list_recordings(task):
    if LOCAL_CURATED is not None:
        return _local_recordings(task)
    saved = ART_DIR / f"recordings_{task}.csv"
    if saved.exists():
        table = pd.read_csv(saved)
        return list(zip(table.participant_id, table.day))
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    recordings = set()
    for f in files:
        if f.startswith("CURATED/") and f.endswith(f"_task-{task}_multimodal.bdf"):
            name = Path(f).name
            recordings.add((name.split("_")[0], int(name.split("_")[1].split("-")[1])))
    recordings = sorted(recordings)
    pd.DataFrame(recordings, columns=["participant_id", "day"]).to_csv(saved, index=False)
    return recordings

def download(path):
    if LOCAL_CURATED is not None and (LOCAL_CURATED.parent / path).exists():
        return LOCAL_CURATED.parent / path
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=RAW_DIR))

def load_metadata(subject, day):
    path = download(f"CURATED/{subject}/{subject}_day-{day}_metadata.json")
    return json.loads(path.read_text(encoding="utf-8"))

def eeg_from_bdf(bdf):
    raw = mne.io.read_raw_bdf(bdf, preload=False)
    eeg = [c for c in raw.ch_names[:64] if c not in EXCLUDED_CHANNELS]
    raw = raw.pick(eeg).load_data()
    raw.set_channel_types({c: "eeg" for c in eeg})
    return raw

def load_eeg(subject, day, task):
    bdf = download(f"CURATED/{subject}/{subject}_day-{day}_task-{task}_multimodal.bdf")
    raw = eeg_from_bdf(bdf)
    _discard(bdf)
    return raw

# %% ---------------- notebook code cell 3 ----------------
def filter_eeg(raw):
    raw.filter(*PASSBAND)
    raw.notch_filter(LINE_FREQ)
    raw.resample(SFREQ)
    raw.set_eeg_reference("average")
    return raw

def band(x, low, high):
    sos = butter(4, [low, high], btype="band", fs=SFREQ, output="sos")
    return sosfiltfilt(sos, x, axis=-1)

# %% ---------------- notebook code cell 4 ----------------
def window_measures(raw):
    x = raw.get_data() * 1e6
    names = raw.ch_names
    pick = lambda channels: [names.index(c) for c in channels if c in names]

    eyes = band(x, 0.5, 15)
    fast = band(x, 20, 100)
    slow = band(x, 0.1, 2)

    frontal = eyes[pick(["Fp1", "Fp2"])].mean(axis=0)
    eyes_left_right = eyes[names.index("F8")] - eyes[names.index("F7")]
    slow_left_right = slow[pick(REGIONS["right"])].mean(axis=0) - slow[pick(REGIONS["left"])].mean(axis=0)
    slow_front_back = slow[pick(REGIONS["front"])].mean(axis=0) - slow[pick(REGIONS["back"])].mean(axis=0)
    regions = {r: pick(channels) for r, channels in REGIONS.items()}

    size, step = int(WINDOW * SFREQ), int(STEP * SFREQ)
    n = (x.shape[1] - size) // step + 1
    if n <= 0:
        return pd.DataFrame()
    # all windows at once (view, no copy): shape (..., n_windows, size)
    windows = lambda signal: sliding_window_view(signal, size, axis=-1)[..., ::step, :]
    ptp = lambda signal: np.ptp(windows(signal), axis=-1)
    # multi-channel RMS = square root of the mean (over channels then time) of squares
    rms = lambda signal: np.sqrt(windows((signal ** 2).mean(axis=0)).mean(axis=-1))
    temporal = pick(TEMPORAL)

    columns = {
        "start_s": np.arange(n) * step / SFREQ,
        "frontal_amplitude": ptp(frontal),
        "left_right_eyes": ptp(eyes_left_right),
        "temporal_fast": rms(fast[temporal]),
        "frontal_fast": rms(fast[regions["front"]]),
        "slow_power": rms(slow),
        "left_right_slow": ptp(slow_left_right),
        "front_back_slow": ptp(slow_front_back),
        "frontal_skew": skew(windows(frontal), axis=-1),
    }
    for band_name, signal in [("eyes", eyes), ("fast", fast), ("slow", slow)]:
        for r, idx in regions.items():
            columns[f"{band_name}_{r}"] = rms(signal[idx])
    return pd.DataFrame(columns)

# %% ---------------- notebook code cell 5 ----------------
def skin_conductance_responses(table, meta):
    sos = butter(2, 1.0, btype="low", fs=1000, output="sos")
    gsr = sosfiltfilt(sos, table.GSR.interpolate(limit_direction="both").to_numpy())[::100]
    origin = meta["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"]
    rows = []
    for event in meta["events"]:
        if event.get("trial_type") != "emotion_video":
            continue
        start = event["onset_s"] - origin
        a, b = int((start + SCR_WINDOW[0]) * 10), int((start + SCR_WINDOW[1]) * 10)
        if a < 0 or b > len(gsr):
            continue
        segment = gsr[a:b]
        # largest rise: max over i of (max of segment[i:]) - segment[i], in one pass
        rise = (np.maximum.accumulate(segment[::-1])[::-1] - segment)[:-1].max()
        peaks, _ = find_peaks(segment, prominence=SCR_PEAK_PROMINENCE)
        rows.append({"marker_id": event.get("marker_id"), "video": event.get("media_file"),
                     "emotion": event.get("emotion_label"), "start_s": start,
                     "valence": event.get("valence_score"), "arousal": event.get("arousal_score"),
                     "scr_amplitude": rise, "scr_peaks": len(peaks)})
    return pd.DataFrame(rows)

def save_body(bdf, meta, recording, videos_path):
    from bdf_loader import load_bdf
    subject, day = recording
    _, table, _ = load_bdf(bdf)
    videos = skin_conductance_responses(table, meta)
    videos.insert(0, "day", day)
    videos.insert(0, "participant_id", subject)
    videos.to_csv(videos_path, index=False)

def process_body(recording):
    subject, day = recording
    videos_path = BODY_DIR / f"videos_{subject}_day-{day}.csv"
    if not videos_path.exists():
        stem = f"CURATED/{subject}/{subject}_day-{day}_task-emotion-video_multimodal"
        download(f"{stem}.record_map")
        bdf = download(f"{stem}.bdf")
        save_body(bdf, load_metadata(subject, day), recording, videos_path)
        _discard(bdf)
    return videos_path

# %% ---------------- notebook code cell 6 ----------------
def eye_tracker_offset(recording, task):
    from bdf_loader import load_bdf
    subject, day = recording
    stem = f"CURATED/{subject}/{subject}_day-{day}_task-{task}_multimodal"
    download(f"{stem}.record_map")
    bdf = download(f"{stem}.bdf")
    _, table, _ = load_bdf(bdf)
    _discard(bdf)
    sos = butter(2, [0.1, 5], btype="band", fs=1000, output="sos")
    heog = np.abs(np.diff(sosfiltfilt(sos, (table.F8 - table.F7).to_numpy())[::10]))
    gaze = np.abs(np.diff(sosfiltfilt(sos, table.gaze_x.interpolate(limit_direction="both").to_numpy())[::10]))
    heog, gaze = (heog - heog.mean()) / heog.std(), (gaze - gaze.mean()) / gaze.std()
    lags = np.arange(-MAX_LAG * 100, MAX_LAG * 100 + 1, 2)
    r = np.array([np.mean(heog[max(0, l):len(heog) + min(0, l)] * gaze[max(0, -l):len(gaze) + min(0, -l)])
                  for l in lags])
    best = np.argmax(r)
    return {"participant_id": subject, "day": day, "task": task, "best_lag_s": lags[best] / 100,
            "r_at_best_lag": r[best], "r_at_zero": r[len(lags) // 2]}

def check_eye_tracker(recordings):
    path = CHECK_DIR / "eye_tracker_offset.csv"
    if not path.exists():
        rows = [eye_tracker_offset(r, task) for r in recordings for task in ("artefact", "emotion-video")]
        pd.DataFrame(rows).to_csv(path, index=False)
    return pd.read_csv(path)

def example_traces(episodes, recording, per_type=1, margin=1.5):
    subject, day = recording
    path = CHECK_DIR / f"traces_{subject}_day-{day}.pkl"
    if not path.exists():
        raw = filter_eeg(load_eeg(subject, day, "emotion-video"))
        x = raw.get_data() * 1e6
        names = raw.ch_names
        pick = lambda channels: [names.index(c) for c in channels if c in names]
        signals = {"vertical EOG (Fp1, Fp2)": band(x[pick(["Fp1", "Fp2"])].mean(axis=0), 0.5, 15),
                   "horizontal EOG (F8 − F7)": band(x[names.index("F8")] - x[names.index("F7")], 0.5, 15),
                   "temporal muscles (20–100 Hz)": band(x[pick(TEMPORAL)], 20, 100).mean(axis=0),
                   "slow left/right (0.1–2 Hz)": band(x[pick(REGIONS["right"])].mean(axis=0)
                                                     - x[pick(REGIONS["left"])].mean(axis=0), 0.1, 2)}
        mine = episodes[(episodes.participant_id == subject) & (episodes.day == day)]
        examples = []
        for artifact_type, part in mine.groupby("type"):
            for _, row in part.sample(n=min(per_type, len(part)), random_state=SEED).iterrows():
                a = int((row.window_start - margin) * SFREQ)
                b = int((row.window_start + WINDOW + margin) * SFREQ)
                if a >= 0 and b <= x.shape[1]:
                    examples.append({"type": artifact_type, "start": row.window_start,
                                     **{k: v[a:b] for k, v in signals.items()}})
        pd.to_pickle(examples, path)
    return pd.read_pickle(path)

# %% ---------------- notebook code cell 7 ----------------
def is_rest(text):
    return text.startswith("repos calme") and "fermes" not in text and "sans clignements" not in text

def instruction_label(text):
    if is_rest(text):
        return "rest"
    for words, label in INSTRUCTIONS.items():
        if words in text:
            return label
    return None

def flag_artifacts(windows, calm):
    reference = windows.loc[calm, list(MEASURES)].median()
    ratios = windows[list(MEASURES)] / reference
    windows[[f"ratio_{m}" for m in MEASURES]] = ratios.to_numpy()
    windows["artifact"] = (ratios > RATIO_THRESHOLD).any(axis=1)
    windows["main_measure"] = np.where(windows.artifact, ratios.idxmax(axis=1), "")
    return windows

# %% ---------------- notebook code cell 8 ----------------
def label_calibration(windows, meta):
    origin = meta["dataset_export"]["segments"]["artefact"]["metadata_time_origin_s"]
    windows["instruction"] = "between"
    for event in meta["events"]:
        if event.get("trial_type") != "artefact":
            continue
        label = instruction_label(event["instruction_text"])
        if label is None:
            continue
        start = event["onset_s"] - origin
        first = start + (0 if label == "rest" else REACTION_TIME)
        inside = (windows.start_s >= first) & (windows.start_s + WINDOW <= start + event["duration_s"])
        windows.loc[inside, "instruction"] = label
    return windows

def label_videos(windows, meta):
    origin = meta["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"]
    windows[["marker_id", "video", "emotion"]] = None
    for event in meta["events"]:
        if event.get("trial_type") != "emotion_video":
            continue
        start = event["onset_s"] - origin
        inside = (windows.start_s >= start) & (windows.start_s + WINDOW <= start + VIDEO_DURATION)
        windows.loc[inside, ["marker_id", "video", "emotion"]] = [
            event.get("marker_id"), event.get("media_file"), event.get("emotion_label")]
    return windows

def process_calibration(recording):
    subject, day = recording
    path = CALIBRATION_DIR / f"{subject}_day-{day}.csv.gz"
    if not path.exists():
        meta = load_metadata(subject, day)
        raw = filter_eeg(load_eeg(subject, day, "artefact"))
        windows = label_calibration(window_measures(raw), meta)
        windows = flag_artifacts(windows, windows.instruction == "rest")
        windows.insert(0, "day", day)
        windows.insert(0, "participant_id", subject)
        windows.to_csv(path, index=False)
    return path

def process_video(recording):
    subject, day = recording
    path = VIDEO_DIR / f"{subject}_day-{day}.csv.gz"
    body_path = BODY_DIR / f"videos_{subject}_day-{day}.csv"
    if path.exists() and body_path.exists():
        return path
    meta = load_metadata(subject, day)
    stem = f"CURATED/{subject}/{subject}_day-{day}_task-emotion-video_multimodal"
    download(f"{stem}.record_map")
    bdf = download(f"{stem}.bdf")
    try:
        if not path.exists():
            raw = filter_eeg(eeg_from_bdf(bdf))
            windows = window_measures(raw)
            del raw
            windows = flag_artifacts(windows, np.ones(len(windows), bool))
            windows = label_videos(windows, meta)
            windows.insert(0, "day", day)
            windows.insert(0, "participant_id", subject)
            windows.to_csv(path, index=False)
            del windows
        if not body_path.exists():
            save_body(bdf, meta, recording, body_path)
    finally:
        _discard(bdf)
    return path

def safe(function, recording):
    try:
        function(recording)
        return None
    except Exception as err:
        return (*recording, str(err))

def cached_recordings(cache_name):
    cache = ART_DIR / cache_name
    if not cache.exists():
        return set()
    table = pd.read_pickle(cache)[["participant_id", "day"]].drop_duplicates()
    return set(zip(table.participant_id, table.day))

def run_all(function, recordings, output_dir, cache_name, prefix=""):
    done = cached_recordings(cache_name)
    todo = [r for r in recordings if r not in done
            and not (output_dir / f"{prefix}{r[0]}_day-{r[1]}.csv.gz").exists()
            and not (output_dir / f"{prefix}{r[0]}_day-{r[1]}.csv").exists()]
    if not todo:
        return []
    # joblib rather than multiprocessing.Pool: Pool hangs on Windows with functions defined in a notebook
    errors = Parallel(n_jobs=N_WORKERS, verbose=5)(delayed(safe)(function, r) for r in todo)
    return [e for e in errors if e]

def read_folder(folder, pattern, cache_name):
    # merged cache, rebuilt only when a per-recording file is newer than it
    cache = ART_DIR / cache_name
    files = sorted(folder.glob(pattern))
    if cache.exists() and (not files or cache.stat().st_mtime > max(f.stat().st_mtime for f in files)):
        return pd.read_pickle(cache)
    if not files:
        raise FileNotFoundError(f"No results in {folder}: run the processing cell above (needs Hugging Face access).")
    table = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    table.to_pickle(cache)
    return table

# %% ---------------- notebook code cell 9 ----------------
calibration_recordings = list_recordings("artefact")
video_recordings = list_recordings("emotion-video")
print(f"{len(calibration_recordings)} calibration blocks, {len(video_recordings)} video recordings "
      f"({len({s for s, _ in video_recordings})} participants)")

errors = run_all(process_calibration, calibration_recordings, CALIBRATION_DIR, "calibration_all.pkl")
errors += run_all(process_video, video_recordings, VIDEO_DIR, "videos_all.pkl")
errors += run_all(process_body, video_recordings, BODY_DIR, "body_all.pkl", prefix="videos_")
print("Errors:", errors or "none")

calibration = read_folder(CALIBRATION_DIR, "*.csv.gz", "calibration_all.pkl")
videos = read_folder(VIDEO_DIR, "*.csv.gz", "videos_all.pkl")
videos["emotion"] = videos.emotion.map(EMOTIONS)
print(f"Calibration block: {calibration.participant_id.nunique()} participants, {len(calibration):,} windows")
print(f"Emotional videos: {videos.participant_id.nunique()} participants, "
      f"{videos.groupby(['participant_id', 'day']).ngroups} recordings, {len(videos):,} windows")

# %% ---------------- notebook code cell 10 ----------------
RATIO_COLUMNS_ALL = [f"ratio_{m}" for m in MEASURES]
order = ["rest"] + ARTIFACT_TYPES
detection = (calibration[calibration.instruction.isin(order)]
             .groupby("instruction").artifact.mean().mul(100).reindex(order).round(1))

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(detection.index, detection.values, color=["#9aa5b1"] + ["#3b6ea8"] * len(ARTIFACT_TYPES))
for i, v in enumerate(detection.values):
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
ax.set_ylabel("% of windows flagged as artefact")
ax.set_title("Calibration block: windows flagged at rest and during each instruction")
ax.set_ylim(0, 100)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
_save_figure()
_show(detection.to_frame("% windows flagged").T, 'table_10')

# %% ---------------- notebook code cell 11 ----------------
strongest = calibration[RATIO_COLUMNS_ALL].max(axis=1)
typical = (strongest[calibration.instruction.isin(order)]
           .groupby(calibration.instruction).quantile([0.25, 0.5, 0.75]).unstack().reindex(order).round(1))
typical.columns = ["25 %", "median", "75 %"]
_show(typical.T, 'table_11')

# %% ---------------- notebook code cell 12 ----------------
RATIO_COLUMNS = [f"ratio_{m}" for m in MEASURES]
rows = []
for t in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
    flagged = (calibration[RATIO_COLUMNS] > t).any(axis=1)
    rest = flagged[calibration.instruction == "rest"].mean()
    instructed = flagged[calibration.instruction.isin(ARTIFACT_TYPES)].mean()
    per_type = flagged[calibration.instruction.isin(ARTIFACT_TYPES)].groupby(calibration.instruction).mean()
    rows.append({"threshold (× calm)": t, "rest flagged %": 100 * rest, "instructed flagged %": 100 * instructed,
                 "gap (points)": 100 * (instructed - rest), "hardest type %": 100 * per_type.min(),
                 "easiest type %": 100 * per_type.max()})
threshold_table = pd.DataFrame(rows).round(1)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(threshold_table["threshold (× calm)"], threshold_table["instructed flagged %"], "o-", color="#3b6ea8", label="instructed artefacts")
ax.plot(threshold_table["threshold (× calm)"], threshold_table["rest flagged %"], "o-", color="#9aa5b1", label="rest")
ax.axvline(RATIO_THRESHOLD, ls="--", color="black", lw=1)
ax.set_xlabel("threshold (× person's calm level)")
ax.set_ylabel("% of windows flagged")
ax.set_ylim(0, 100)
ax.set_title("Threshold sensitivity (calibration block)")
ax.legend()
plt.tight_layout()
_save_figure()
_show(threshold_table, 'table_12')

# %% ---------------- notebook code cell 13 ----------------
signature = (calibration[calibration.instruction.isin(ARTIFACT_TYPES)]
             .groupby("instruction")[RATIO_COLUMNS].median().reindex(ARTIFACT_TYPES))
signature.columns = list(MEASURES.values())

fig, ax = plt.subplots(figsize=(9, 4.5))
image = ax.imshow(np.log2(signature.to_numpy()), cmap="Blues", vmin=0, vmax=3)
ax.set_xticks(range(len(signature.columns)), signature.columns, rotation=35, ha="right")
ax.set_yticks(range(len(signature.index)), signature.index)
for i in range(signature.shape[0]):
    for j in range(signature.shape[1]):
        ax.text(j, i, f"×{signature.iat[i, j]:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(image, label="times the calm level (log2 scale)")
ax.set_title("Signature of each artefact type (median, calibration block)")
plt.tight_layout()
_save_figure()

# %% ---------------- notebook code cell 14 ----------------
FEATURES = list(MEASURES) + [f"{b}_{r}" for b in ("eyes", "fast", "slow") for r in REGIONS]

def model_inputs(windows, calm):
    reference = windows.loc[calm, FEATURES].median()
    inputs = np.log(windows[FEATURES] / reference)
    inputs["frontal_skew"] = windows.frontal_skew
    return inputs

calibration_inputs = pd.concat([model_inputs(g, g.instruction == "rest")
                                for _, g in calibration.groupby(["participant_id", "day"])]).loc[calibration.index]
finite = np.isfinite(calibration_inputs).all(axis=1)
keep = calibration.instruction.isin(ARTIFACT_TYPES) & finite
X = calibration_inputs[keep]
y = calibration.instruction[keep].to_numpy()
groups = calibration.participant_id[keep].to_numpy()
print(f"{len(X):,} windows from {len(np.unique(groups))} participants, {X.shape[1]} features per window")
_show(pd.Series(y).value_counts().reindex(ARTIFACT_TYPES).to_frame("windows").T, 'table_14')

# %% ---------------- notebook code cell 15 ----------------
N_FOLDS = 5
CHANCE = 1 / len(ARTIFACT_TYPES)
folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups))
scores, predictions = [], {}

def evaluate(name, model, grid):
    predicted = np.empty(len(y), dtype=object)
    for k, (train, test) in enumerate(folds):
        if grid:
            search = GridSearchCV(clone(model), grid, cv=GroupKFold(3), scoring="balanced_accuracy", n_jobs=-1)
            search.fit(X.iloc[train], y[train], groups=groups[train])
            fitted, params = search, str(search.best_params_)
        else:
            fitted, params = clone(model).fit(X.iloc[train], y[train]), "-"
        predicted[test] = fitted.predict(X.iloc[test])
        scores.append({"model": name, "fold": k,
                       "balanced_accuracy": balanced_accuracy_score(y[test], predicted[test]),
                       "f1_macro": f1_score(y[test], predicted[test], average="macro"),
                       "best_params": params})
    predictions[name] = predicted
    result = pd.DataFrame([s for s in scores if s["model"] == name])
    print(f"{name}: balanced accuracy {result.balanced_accuracy.mean():.3f} ± {result.balanced_accuracy.std():.3f}, "
          f"F1 {result.f1_macro.mean():.3f} (chance = {CHANCE:.3f})")
    return result[["fold", "balanced_accuracy", "f1_macro", "best_params"]].round(3)

class MainMeasureRule(BaseEstimator, ClassifierMixin):
    # baseline: the type is decided by the measure that rose the most (as `main_measure`)
    def fit(self, X, y):
        top = X[list(MEASURES)].idxmax(axis=1)
        self.mapping_ = pd.crosstab(top, y).idxmax(axis=1).to_dict()
        self.default_ = pd.Series(y).mode()[0]
        self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        return X[list(MEASURES)].idxmax(axis=1).map(self.mapping_).fillna(self.default_).to_numpy()

# %% ---------------- notebook code cell 16 ----------------
evaluate("Chance", DummyClassifier(strategy="stratified", random_state=SEED), None)
_show(evaluate("Rule (main measure)", MainMeasureRule(), None), 'table_16')

# %% ---------------- notebook code cell 17 ----------------
logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
logistic_grid = {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}
_show(evaluate("Logistic regression", logistic, logistic_grid), 'table_17')

# %% ---------------- notebook code cell 18 ----------------
svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
svm_grid = {"svc__C": [0.1, 1.0, 10.0]}
_show(evaluate("SVM", svm, svm_grid), 'table_18')

# %% ---------------- notebook code cell 19 ----------------
forest = RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
forest_grid = {"min_samples_leaf": [5, 20]}
_show(evaluate("Random forest", forest, forest_grid), 'table_19')

# %% ---------------- notebook code cell 20 ----------------
MODELS = ["Logistic regression", "SVM", "Random forest"]
ALL = ["Chance", "Rule (main measure)"] + MODELS
COLORS = {"Chance": "#c9c9c9", "Rule (main measure)": "#9aa5b1",
          "Logistic regression": "#2a6fdb", "SVM": "#e07b39", "Random forest": "#3a9d5d"}
scores_table = pd.DataFrame(scores)
summary = scores_table.groupby("model")[["balanced_accuracy", "f1_macro"]].agg(["mean", "std"]).reindex(ALL).round(3)

def participant_scores(name):
    table = pd.DataFrame({"participant": groups, "true": y, "predicted": predictions[name].astype(str)})
    return table.groupby("participant").apply(lambda d: balanced_accuracy_score(d.true, d.predicted))

per_participant = pd.DataFrame({name: participant_scores(name) for name in ALL})
summary[("participants above chance", "%")] = [round(100 * (per_participant[m] > CHANCE).mean(), 1) for m in ALL]
summary[("participants", "median score")] = per_participant.median().round(3).to_numpy()
summary[("Wilcoxon vs chance", "p")] = [fmt_p(wilcoxon(per_participant[m] - CHANCE, alternative="greater").pvalue) for m in ALL]
_show(summary, 'table_20')

# %% ---------------- notebook code cell 21 ----------------
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, name in enumerate(ALL):
    values = scores_table.loc[scores_table.model == name, "balanced_accuracy"]
    ax.bar(i, values.mean(), yerr=values.std(), color=COLORS[name], capsize=4, alpha=0.9)
    ax.scatter(np.full(len(values), i) + np.linspace(-0.15, 0.15, len(values)), values, color="black", s=12, zorder=3)
    ax.text(i, values.mean() + 0.04, f"{values.mean():.2f}", ha="center", fontsize=9)
ax.axhline(CHANCE, ls="--", color="black", lw=1)
ax.set_xticks(range(len(ALL)), ALL, rotation=12)
ax.set_ylabel("balanced accuracy on unseen participants")
ax.set_ylim(0, 1)
ax.set_title("Recognising the 7 artefact types")
ax.legend(handles=[Line2D([], [], ls="--", color="black", lw=1, label=f"chance = {CHANCE:.2f}"),
                   Line2D([], [], marker="o", ls="", color="black", markersize=4, label="one fold"),
                   Line2D([], [], marker="_", ls="", color="black", markersize=10, label="error bar = SD")],
          loc="upper left", fontsize=8)
plt.tight_layout()
_save_figure()

# %% ---------------- notebook code cell 22 ----------------
pairs = [("SVM", "Rule (main measure)")] + list(combinations(MODELS, 2))
tests = []
for a, b in pairs:
    diff = per_participant[a] - per_participant[b]
    p = wilcoxon(per_participant[a], per_participant[b]).pvalue
    tests.append({"comparison": f"{a} vs {b}", "mean difference": round(diff.mean(), 3),
                  "% participants better": round(100 * (diff > 0).mean(), 1), "p-value": fmt_p(p),
                  f"significant (Bonferroni ×{len(pairs)})": p * len(pairs) < 0.05})
_show(pd.DataFrame(tests), 'table_22')

# %% ---------------- notebook code cell 23 ----------------
BEST = summary.loc[MODELS, ("balanced_accuracy", "mean")].idxmax()
print("Best model:", BEST)
matrix = confusion_matrix(y, predictions[BEST].astype(str), labels=ARTIFACT_TYPES, normalize="true")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(ARTIFACT_TYPES)), ARTIFACT_TYPES, rotation=40, ha="right")
ax.set_yticks(range(len(ARTIFACT_TYPES)), ARTIFACT_TYPES)
for i in range(len(ARTIFACT_TYPES)):
    for j in range(len(ARTIFACT_TYPES)):
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if matrix[i, j] > 0.5 else "black")
ax.set_xlabel("predicted type")
ax.set_ylabel("true type (instruction)")
ax.set_title(f"Confusion matrix, {BEST} (unseen participants)")
fig.colorbar(image, fraction=0.046)
plt.tight_layout()
_save_figure()
per_type = pd.DataFrame({name: f1_score(y, predictions[name].astype(str), labels=ARTIFACT_TYPES, average=None)
                         for name in ["Rule (main measure)"] + MODELS}, index=ARTIFACT_TYPES).round(2)
_show(per_type, 'table_23')

# %% ---------------- notebook code cell 24 ----------------
rng = np.random.default_rng(SEED)
per_person = calibration.loc[keep].groupby("participant_id").size()
rest_pool = calibration[(calibration.instruction == "rest") & finite]
rest_sample = []
for pid, part in rest_pool.groupby("participant_id"):
    if pid in per_person.index:
        n = min(len(part), int(round(per_person[pid] / len(ARTIFACT_TYPES))))
        rest_sample += list(rng.choice(part.index, n, replace=False))
idx8 = calibration.index[keep].append(pd.Index(rest_sample))
X8 = calibration_inputs.loc[idx8]
y8 = calibration.instruction.loc[idx8].replace({"rest": "no artefact"}).to_numpy()
g8 = calibration.participant_id.loc[idx8].to_numpy()
LABELS8 = ARTIFACT_TYPES + ["no artefact"]

pred8 = np.empty(len(y8), dtype=object)
fold_scores8 = []
for train, test in StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X8, y8, g8):
    search = GridSearchCV(clone(svm), svm_grid, cv=GroupKFold(3), scoring="balanced_accuracy", n_jobs=-1)
    search.fit(X8.iloc[train], y8[train], groups=g8[train])
    pred8[test] = search.predict(X8.iloc[test])
    fold_scores8.append(balanced_accuracy_score(y8[test], pred8[test]))
print(f"8-class SVM: balanced accuracy {np.mean(fold_scores8):.3f} ± {np.std(fold_scores8, ddof=1):.3f} "
      f"(chance = {1 / 8:.3f}), {len(X8):,} windows")
matrix8 = pd.DataFrame(confusion_matrix(y8, pred8.astype(str), labels=LABELS8, normalize="true"),
                       index=LABELS8, columns=LABELS8).round(2)
_show(matrix8, 'table_24')

# %% ---------------- notebook code cell 25 ----------------
CANDIDATES = {"Logistic regression": (logistic, logistic_grid), "SVM": (svm, svm_grid), "Random forest": (forest, forest_grid)}
model, grid = CANDIDATES[BEST]
final_model = GridSearchCV(clone(model), grid, cv=GroupKFold(3), scoring="balanced_accuracy",
                           n_jobs=-1).fit(X, y, groups=groups).best_estimator_

def artifact_episodes(windows):
    windows = windows.sort_values(["participant_id", "day", "start_s"])
    new_recording = (windows.participant_id != windows.participant_id.shift()) | (windows.day != windows.day.shift())
    starts = windows.artifact & (~windows.artifact.shift(fill_value=False) | new_recording)
    flagged = windows.assign(episode=starts.cumsum())[windows.artifact]
    flagged = flagged.assign(strength=flagged[RATIO_COLUMNS].max(axis=1))
    strongest = flagged.groupby("episode").strength.idxmax()
    episodes = flagged.loc[strongest, ["participant_id", "day", "start_s", "marker_id", "emotion"]].copy()
    episodes["window"] = strongest.to_numpy()
    episodes["duration_s"] = flagged.groupby("episode").size().to_numpy() * STEP + (WINDOW - STEP)
    return episodes.rename(columns={"start_s": "window_start"})

video_inputs = pd.concat([model_inputs(g, np.ones(len(g), bool)) for _, g in videos.groupby(["participant_id", "day"])])
episodes = artifact_episodes(videos)
episode_inputs = video_inputs.loc[episodes.window].replace([np.inf, -np.inf], np.nan).fillna(X.median())
episodes["type"] = final_model.predict(episode_inputs)

n_hours = videos.groupby(["participant_id", "day"]).start_s.max().sum() / 3600
print(f"{len(episodes):,} artefacts in {n_hours:.0f} h of EEG ({len(episodes) / (n_hours * 60):.1f} per minute), "
      f"{100 * videos.artifact.mean():.1f} % of 1-s windows contaminated; "
      f"median episode duration {episodes.duration_s.median():.1f} s")
type_counts = episodes.type.value_counts().reindex(ARTIFACT_TYPES)
_show(type_counts.to_frame("artefacts").assign(percent=lambda t: (100 * t.artefacts / t.artefacts.sum()).round(1)).T, 'table_25')

# %% ---------------- notebook code cell 26 ----------------
TYPE_COLORS = {"blink": "#2a6fdb", "eyes left-right": "#6fa0ec", "eyes up-down": "#a9c6f5",
               "head turn": "#3a9d5d", "head nod": "#8cc79f", "jaw clench": "#e07b39", "swallow": "#f2b48a"}
in_video = episodes[episodes.emotion.notna()]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ordered = type_counts.sort_values()
ax[0].barh(ordered.index, ordered.values, color=[TYPE_COLORS[t] for t in ordered.index])
for i, value in enumerate(ordered.values):
    ax[0].text(value, i, f" {value:,}", va="center")
ax[0].set_xlabel("number of artefacts")
ax[0].set_title(f"{len(episodes):,} artefacts during the video task, by type")
ax[0].set_xlim(0, ordered.max() * 1.18)

share = pd.crosstab(in_video.emotion, in_video.type, normalize="index").reindex(columns=ARTIFACT_TYPES) * 100
share = share.loc[share.index.sort_values()]
left = np.zeros(len(share))
for t in ARTIFACT_TYPES:
    ax[1].barh(share.index, share[t], left=left, color=TYPE_COLORS[t], label=t)
    left += share[t].to_numpy()
ax[1].set_xlabel("% of artefacts during the video")
ax[1].set_title("Artefact types by video emotion")
ax[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
plt.tight_layout()
_save_figure()
_show(share.round(1), 'table_26')

# %% ---------------- notebook code cell 27 ----------------
final_model8 = GridSearchCV(clone(svm), svm_grid, cv=GroupKFold(3), scoring="balanced_accuracy",
                            n_jobs=-1).fit(X8, y8, groups=g8).best_estimator_
episodes["type_8class"] = final_model8.predict(episode_inputs)
reject = pd.crosstab(episodes.type, episodes.type_8class == "no artefact", normalize="index")[True].mul(100)
print(f"Episodes predicted 'no artefact' by the 8-class model: {100 * (episodes.type_8class == 'no artefact').mean():.1f} %")
_show(reject.reindex(ARTIFACT_TYPES).round(1).to_frame("% of these episodes that look like rest").T, 'table_27')

# %% ---------------- notebook code cell 28 ----------------
check_recordings = [r for r in calibration_recordings if r in set(video_recordings)][::10][:N_CHECK]
offsets = check_eye_tracker(check_recordings)
_show(offsets.groupby("task")[["best_lag_s", "r_at_best_lag", "r_at_zero"]].median().round(2), 'table_28')

# %% ---------------- notebook code cell 29 ----------------
sample_recordings = check_recordings[:3]
examples = [e for r in sample_recordings for e in example_traces(episodes, r)]
chosen = {}
for e in examples:
    chosen.setdefault(e["type"], e)
signal_names = [k for k in examples[0] if k not in ("type", "start")]
time_axis = np.arange(len(examples[0][signal_names[0]])) / SFREQ - 1.5

fig, axes = plt.subplots(len(ARTIFACT_TYPES), len(signal_names), figsize=(14, 12), sharex=True)
for i, artifact_type in enumerate(ARTIFACT_TYPES):
    for j, name in enumerate(signal_names):
        ax = axes[i, j]
        ax.axvspan(0, WINDOW, color="#f2d16b", alpha=0.35, lw=0)
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        if artifact_type in chosen:
            trace = chosen[artifact_type][name]
            ax.plot(time_axis[:len(trace)], trace, color=TYPE_COLORS[artifact_type], lw=1)
        else:
            ax.text(0.5, 0.5, "no example", transform=ax.transAxes, ha="center", va="center", fontsize=8, color="grey")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3, lw=0.5)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_title(name, fontsize=10)
        if j == 0:
            ax.set_ylabel(f"{artifact_type}\n(µV)", fontsize=9, rotation=0, ha="right", va="center")
for ax in axes[-1]:
    ax.set_xlabel("time (s)", fontsize=9)
fig.suptitle("One example of each artefact type detected during the videos", fontsize=14)
fig.legend(handles=[Patch(color="#f2d16b", alpha=0.6, label="Yellow: 1-s window flagged and classified by the model")],
           loc="upper center", bbox_to_anchor=(0.5, 0.965), frameon=False, fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.94])
_save_figure()

# %% ---------------- notebook code cell 30 ----------------
body = read_folder(BODY_DIR, "videos_*.csv", "body_all.pkl")
body["emotion"] = body.emotion.map(EMOTIONS)
body["reacted"] = body.scr_amplitude >= SCR_MIN_AMPLITUDE
body["high_arousal"] = body.arousal >= HIGH_AROUSAL

KEY = ["participant_id", "day", "marker_id"]
video_windows = videos[videos.marker_id.notna()].assign(marker_id=lambda d: d.marker_id.astype(int))

def per_video_contamination(threshold=RATIO_THRESHOLD):
    flagged = (video_windows[RATIO_COLUMNS] > threshold).any(axis=1)
    return flagged.groupby([video_windows[k] for k in KEY]).mean().mul(100).rename("artifact_pct")

counts = (in_video.assign(marker_id=in_video.marker_id.astype(int))
          .groupby(KEY + ["type"]).size().unstack(fill_value=0).reindex(columns=ARTIFACT_TYPES, fill_value=0))
trials = body.merge(per_video_contamination().reset_index(), on=KEY, how="inner")
trials = trials.merge(counts.reset_index(), on=KEY, how="left").fillna({t: 0 for t in ARTIFACT_TYPES})
trials["position"] = trials.groupby(["participant_id", "day"]).start_s.rank(pct=True)
print(f"{len(trials):,} videos from {trials.participant_id.nunique()} participants")
print(f"Skin-conductance response (rise ≥ {SCR_MIN_AMPLITUDE} µS): {100 * trials.reacted.mean():.1f} % of videos")
print(f"High self-rated arousal (≥ {HIGH_AROUSAL}/9): {100 * trials.high_arousal.mean():.1f} % of videos")
print(f"Spearman correlation between SCR amplitude and arousal: {trials[['scr_amplitude', 'arousal']].corr('spearman').iat[0, 1]:.2f}")
_show(trials.groupby("emotion")[["scr_amplitude", "arousal", "reacted", "high_arousal"]].mean().round(2).sort_values("arousal"), 'table_30')

# %% ---------------- notebook code cell 31 ----------------
def paired_test(table, column, measure):
    by_person = table.groupby(["participant_id", column])[measure].mean().unstack().dropna()
    p = wilcoxon(by_person[True], by_person[False]).pvalue
    return {"reaction": column, "measure": measure, "participants": len(by_person),
            "without reaction": by_person[False].mean(), "with reaction": by_person[True].mean(),
            "difference": (by_person[True] - by_person[False]).mean(), "p": p}

q2 = pd.DataFrame([paired_test(trials, c, m) for c in ("reacted", "high_arousal") for m in ["artifact_pct"] + ARTIFACT_TYPES])
q2["significant (Bonferroni ×16)"] = q2.p * len(q2) < 0.05
q2_display = q2.round(3).assign(p=q2.p.map(fmt_p))
_show(q2_display, 'table_31')

# %% ---------------- notebook code cell 32 ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
width = 0.38
for k, (column, title, legend) in enumerate([("reacted", "a skin-conductance response", "skin response"),
                                             ("high_arousal", "a self-rated arousal ≥ 6", "high arousal")]):
    part = q2[(q2.reaction == column) & q2.measure.isin(ARTIFACT_TYPES)].set_index("measure").reindex(ARTIFACT_TYPES)
    x = np.arange(len(ARTIFACT_TYPES))
    ax[k].bar(x - width / 2, part["without reaction"], width, color="#9aa5b1", label="no")
    ax[k].bar(x + width / 2, part["with reaction"], width, color="#3b6ea8", label="yes")
    for i, (sig, top) in enumerate(zip(part["significant (Bonferroni ×16)"], part[["without reaction", "with reaction"]].max(axis=1))):
        if sig:
            ax[k].text(i, top, "*", ha="center", fontsize=14)
    ax[k].set_xticks(x, ARTIFACT_TYPES, rotation=30, ha="right")
    ax[k].set_ylabel("artefacts per video (mean per participant)")
    ax[k].set_title(f"Artefacts with or without {title}")
    ax[k].legend(title=legend)
fig.text(0.5, 0.01, "* significant after Bonferroni correction (16 tests)", ha="center", fontsize=9)
plt.tight_layout(rect=[0, 0.04, 1, 1])
_save_figure()

# %% ---------------- notebook code cell 33 ----------------
def scr_effect(table, column="reacted"):
    r = paired_test(table, column, "artifact_pct")
    return {"participants": r["participants"], "with SCR %": round(r["with reaction"], 1),
            "without SCR %": round(r["without reaction"], 1), "difference": round(r["difference"], 2), "p": fmt_p(r["p"])}

robustness = []
# 1. threshold
for t in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
    table_t = body.merge(per_video_contamination(t).reset_index(), on=KEY, how="inner")
    arousal = paired_test(table_t, "high_arousal", "artifact_pct")
    robustness.append({"check": f"threshold {t}×", **scr_effect(table_t),
                       "arousal difference": round(arousal["difference"], 2), "arousal p": fmt_p(arousal["p"])})

# 2. GSR quality: flat / stuck sensors, or a response in almost every video
gsr = trials.groupby(["participant_id", "day"]).agg(max_rise=("scr_amplitude", "max"),
                                                    distinct=("scr_amplitude", "nunique"),
                                                    response_rate=("reacted", "mean"))
faulty = gsr.index[(gsr.max_rise < 0.01) | (gsr.distinct <= 3) | (gsr.response_rate > 0.9)]
clean = trials[~trials.set_index(["participant_id", "day"]).index.isin(faulty)]
print(f"GSR quality: {((gsr.max_rise < 0.01) | (gsr.distinct <= 3)).sum()} of {len(gsr)} recordings flat or stuck, "
      f"{(gsr.response_rate > 0.9).sum()} with a response in > 90 % of videos, "
      f"{(gsr.response_rate == 0).sum()} with no response at all")
robustness.append({"check": f"without {len(faulty)} faulty GSR recordings", **scr_effect(clean)})

# 3. trial order
robustness.append({"check": "first half of the session", **scr_effect(trials[trials.position <= 0.5])})
robustness.append({"check": "second half of the session", **scr_effect(trials[trials.position > 0.5])})

# 4. same emotion
by_person_emotion = trials.groupby(["participant_id", "emotion", "reacted"]).artifact_pct.mean().unstack().dropna()
within_emotion = (by_person_emotion[True] - by_person_emotion[False]).groupby(level=0).mean()
robustness.append({"check": "within the same emotion", "participants": len(within_emotion),
                   "difference": round(within_emotion.mean(), 2), "p": fmt_p(wilcoxon(within_emotion).pvalue)})

# 5. within-person regression: contamination ~ SCR + emotion + position, participant-demeaned
reg = trials[["participant_id", "artifact_pct", "reacted", "position", "emotion"]].copy()
dummies = pd.get_dummies(reg.emotion, drop_first=True).astype(float)
design = pd.concat([reg[["reacted", "position"]].astype(float), dummies], axis=1)
design = design - design.groupby(reg.participant_id).transform("mean")
outcome = reg.artifact_pct - reg.groupby("participant_id").artifact_pct.transform("mean")
A, b = design.to_numpy(), outcome.to_numpy()
coef = np.linalg.lstsq(A, b, rcond=None)[0]
rows_of = {p: np.where(reg.participant_id.to_numpy() == p)[0] for p in reg.participant_id.unique()}
ids = np.array(list(rows_of))
boot = []
for _ in range(500):
    sample = np.concatenate([rows_of[p] for p in rng.choice(ids, len(ids))])
    boot.append(np.linalg.lstsq(A[sample], b[sample], rcond=None)[0][0])
low, high = np.percentile(boot, [2.5, 97.5])
robustness.append({"check": "fixed-effects regression (+ emotion, + position)", "participants": len(ids),
                   "difference": round(coef[0], 2), "p": f"95% CI [{low:.1f}; {high:.1f}]"})
print(f"Trial position: Spearman with contamination {spearmanr(trials.position, trials.artifact_pct).correlation:.2f}, "
      f"with SCR {spearmanr(trials.position, trials.reacted).correlation:.2f}; regression coefficient {coef[1]:.1f} points "
      f"from first to last video")
robustness_table = pd.DataFrame(robustness).fillna("")
_show(robustness_table, 'table_33')

# %% ---------------- notebook code cell 34 ----------------
th = robustness_table[robustness_table.check.str.startswith("threshold")]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
x = [float(c.split()[1][:-1]) for c in th.check]
ax[0].plot(x, th["with SCR %"], "o-", color="#3b6ea8", label="videos with SCR")
ax[0].plot(x, th["without SCR %"], "o-", color="#9aa5b1", label="videos without SCR")
ax[0].set_xlabel("threshold (× calm level)")
ax[0].set_ylabel("% contaminated windows (mean per participant)")
ax[0].set_title("The SCR effect at every threshold")
ax[0].legend()
others = robustness_table[~robustness_table.check.str.startswith("threshold")]
ax[1].barh(others.check[::-1], others.difference[::-1].astype(float), color="#3b6ea8")
ax[1].axvline(0, color="black", lw=1)
ax[1].set_xlabel("extra contaminated windows with SCR (points)")
ax[1].set_title("The SCR effect under each control")
plt.tight_layout()
_save_figure()

# %% ---------------- notebook code cell 35 ----------------
trials["artifact_vs_own_mean"] = trials.artifact_pct - trials.groupby("participant_id").artifact_pct.transform("mean")
emotion_rows = []
for emotion, part in trials.groupby("emotion"):
    by_person = part.groupby("participant_id").artifact_vs_own_mean.mean()
    emotion_rows.append({"emotion": emotion, "participants": len(by_person),
                         "% contaminated (mean)": part.artifact_pct.mean(),
                         "deviation from own mean (points)": by_person.mean(), "p": wilcoxon(by_person).pvalue})
by_emotion = pd.DataFrame(emotion_rows).sort_values("deviation from own mean (points)")
by_emotion["significant (Bonferroni ×12)"] = by_emotion.p * len(by_emotion) < 0.05

fig, ax = plt.subplots(figsize=(7.5, 4.5))
colors = np.where(by_emotion["significant (Bonferroni ×12)"],
                  np.where(by_emotion["deviation from own mean (points)"] > 0, "#c0392b", "#2a6fdb"), "#9aa5b1")
ax.barh(by_emotion.emotion, by_emotion["deviation from own mean (points)"], color=colors)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("% contaminated windows, deviation from the participant's mean (points)")
ax.set_title("Which videos bring more artefacts?")
ax.legend(handles=[Patch(color="#c0392b", label="More artefacts than usual"),
                   Patch(color="#2a6fdb", label="Fewer artefacts than usual"),
                   Patch(color="#9aa5b1", label="Not significant")],
          loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
plt.tight_layout()
_save_figure()
_show(by_emotion.round(3).assign(p=by_emotion.p.map(fmt_p)), 'table_35')
