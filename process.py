"""Extract band-power features per emotion-video trial.

Reads CURATED/P*/P*_day-*_task-emotion-video_*.bdf with mne (no pyedflib),
uses the .record_map to keep EEG channels only, and the metadata.json to
locate each video trial inside the segment.

Outputs:
  out/features.tsv  — one row per trial, with band power per electrode
  out/summary.tsv   — one row per recording
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Band definitions in Hz
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta":  (13.0, 30.0),
}
def read_eeg_channels(record_map_path: Path) -> list[int]:
    """Return the 0-based indices of EEG channels from a record_map."""
    with open(record_map_path) as f:
        rm = json.load(f)
    start, end = rm["stream_map"]["0"]["EEG"]["channel_ranges"]
    return list(range(start, end + 1))

def load_segment(bdf: Path, record_map: Path):
    """Load a BDF, keep only EEG channels, return (raw_eeg, sfreq)."""
    import mne

    # preload=False : ne charge pas les données en mémoire
    raw = mne.io.read_raw_bdf(str(bdf), preload=False, verbose="ERROR")
    eeg_idx = read_eeg_channels(record_map)
    eeg_names = [raw.ch_names[i] for i in eeg_idx]
    raw.pick(eeg_names)
    return raw, float(raw.info["sfreq"])

# def band_power(raw, start_s: float, end_s: float, sfreq: float) -> dict:
#     """Mean band power (uV^2) per electrode over [start_s, end_s]."""
#     from scipy.integrate import trapezoid
#     from scipy.signal import welch

#     i0 = max(0, int(round(start_s * sfreq)))
#     i1 = min(raw.n_times, int(round(end_s * sfreq)))
#     if i1 <= i0:
#         return {}

#     data = raw.get_data(start=i0, stop=i1)  # (n_channels, n_samples), volts
#     data_uv = data * 1e6                     # V -> uV

#     window = min(int(round(2.0 * sfreq)), data.shape[1])
#     if window < 2:
#         return {}

#     freqs, psd = welch(data_uv, fs=sfreq, nperseg=window,
#                        noverlap=window // 2, axis=1)

#     out = {}
#     for band, (fmin, fmax) in BANDS.items():
#         mask = (freqs >= fmin) & (freqs <= fmax)
#         if not mask.any():
#             continue
#         power = trapezoid(psd[:, mask], x=freqs[mask], axis=1)
#         for ch_name, p in zip(raw.ch_names, power):
#             out[f"{band}_{ch_name}"] = float(p)
#     return out

#version plus econome
def band_power(raw, start_s: float, end_s: float, sfreq: float) -> dict:
    """Mean band power (uV^2) per electrode over [start_s, end_s]."""
    from scipy.integrate import trapezoid
    from scipy.signal import welch
    i0 = max(0, int(round(start_s * sfreq)))
    i1 = min(raw.n_times, int(round(end_s * sfreq)))
    if i1 <= i0:
        return {}
    n_samples = i1 - i0
    window = min(int(round(2.0 * sfreq)), n_samples)
    if window < 2:
        return {}
    out = {}
    # Process one EEG channel at a time to limit memory usage
    for ch_name in raw.ch_names:
        data = raw.get_data(
            picks=[ch_name],
            start=i0,
            stop=i1
        )[0]  # Signal in volts
        freqs, psd = welch(
            data,
            fs=sfreq,
            nperseg=window,
            noverlap=window // 2
        )
        # V^2/Hz -> uV^2/Hz
        psd_uv = psd * 1e12
        for band, (fmin, fmax) in BANDS.items():
            mask = (freqs >= fmin) & (freqs <= fmax)
            if not mask.any():
                continue
            power = trapezoid(
                psd_uv[mask],
                x=freqs[mask]
            )
            out[f"{band}_{ch_name}"] = float(power)
    return out

def process(data_dir: Path, out_dir: Path) -> None:
    """Extract band-power features for every emotion-video trial."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_files = sorted(
        data_dir.glob("CURATED/P*/P*_metadata.json")
    )
    print(f"{len(metadata_files)} metadata file(s) found")
    rows = []
    for meta_path in metadata_files:
        participant = meta_path.parent.name
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        seg = meta.get(
            "dataset_export", {}
        ).get(
            "segments", {}
        ).get("emotion-video")
        if seg is None:
            print(f"{meta_path.name}: no emotion-video segment")
            continue
        # Read the exact filenames declared in the metadata
        bdf = meta_path.parent / seg["file"]
        record_map = meta_path.parent / seg["record_map"]
        if not bdf.exists():
            print(f"Missing EEG file: {bdf}")
            continue
        if not record_map.exists():
            print(f"Missing record_map: {record_map}")
            continue
        origin = float(seg["metadata_time_origin_s"])
        print(f"\n{bdf.name}: loading...")
        raw, sfreq = load_segment(bdf, record_map)
        print(
            f"  {len(raw.ch_names)} EEG channels, "
            f"{sfreq} Hz, {raw.n_times / sfreq:.1f}s"
        )
        n_trials = 0
        for ev in meta["events"]:
            if ev.get("trial_type") != "emotion_video":
                continue
            start = float(ev["onset_s"]) - origin
            dur = float(ev["duration_s"])
            end = start + dur
            if start < 0 or end > raw.n_times / sfreq:
                print(f"  Event {ev.get('marker_id')}: outside recording")
                continue
            feats = band_power(raw, start, end, sfreq)
            if not feats:
                continue
            feats.update({
                "participant": participant,
                "day": meta_path.stem.split("_day-")[1],
                "marker_id": ev["marker_id"],
                "emotion_label": ev.get("emotion_label"),
                "media_file": ev.get("media_file"),
                "valence_score": ev.get("valence_score"),
                "arousal_score": ev.get("arousal_score"),
                "start_s": round(start, 3),
                "duration_s": dur,
            })
            rows.append(feats)
            n_trials += 1
        print(f"  {n_trials} trials extracted")
        raw.close()
    if not rows:
        print("\nNo trials extracted. Check the missing EEG files above.")
        return
    df = pd.DataFrame(rows)
    id_cols = [
        "participant", "day", "marker_id",
        "emotion_label", "media_file",
        "valence_score", "arousal_score",
        "start_s", "duration_s"
    ]
    feat_cols = [
        c for c in df.columns if c not in id_cols
    ]
    df = df[id_cols + feat_cols]
    out_path = out_dir / "features.tsv"
    df.to_csv(out_path, sep="\t", index=False)
    print(
        f"\nWrote {out_path}: "
        f"{len(df)} trials, {len(feat_cols)} EEG features"
    )
    summary = df.groupby(["participant", "day"]).agg(
        n_trials=("marker_id", "count"),
        n_emotions=("emotion_label", "nunique"),
    ).reset_index()
    summary.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    print(f"Wrote {out_dir / 'summary.tsv'}")
    train_and_predict(df, out_dir)




def train_and_predict(features_df, out_dir):
    """Train and evaluate a classifier using emotion labels from metadata."""
    # Keep only trials with a valid emotion label
    df = features_df.dropna(subset=["emotion_label"]).copy()
    if df.empty:
        print("No labelled emotion trials found.")
        return
    # Features
    feat_cols = [
        c for c in df.columns
        if any(c.startswith(b + "_") for b in BANDS)
    ]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["emotion_label"].to_numpy()
    print("\nClassification dataset:")
    print("Number of trials:", len(df))
    print("Number of features:", len(feat_cols))
    print("\nEmotion distribution:")
    print(df["emotion_label"].value_counts())
    # Check number of classes
    if len(set(y)) < 2:
        print("At least two emotion classes are required.")
        return
    # With one participant, GroupKFold is not appropriate.
    # Use StratifiedKFold only if each class has enough samples.
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    class_counts = pd.Series(y).value_counts()
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        print("Not enough trials per emotion for cross-validation.")
        print("Collect more trials before evaluating the classifier.")
        return
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    )
    scores = cross_val_score(
        clf,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )
    print("\nCross-validation accuracy:")
    print(scores)
    print("Mean accuracy:", scores.mean())
    # Train a final model on all available trials
    clf.fit(X, y)
    predictions = clf.predict(X)
    results = df[
        ["participant", "day", "marker_id",
         "emotion_label", "media_file"]
    ].copy()
    results["predicted_emotion"] = predictions
    results.to_csv(
        out_dir / "predictions.tsv",
        sep="\t",
        index=False
    )
    print("\nPredictions saved.")

if __name__ == "__main__":
    # test local: run against ./sample and write to ./out
    process(Path("sample"), Path("out"))


        