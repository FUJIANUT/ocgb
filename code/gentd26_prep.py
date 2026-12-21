"""GenTD26 preprocessing: pod state stream + drift ground truth.

Joins pod_gpu_duty_cycle / pod_gpu_memory_used_bytes / pod_memory_util on
(container_ip, timestamp bucket) into a time-ordered stream of pod state
vectors, and extracts per-container pipeline-update events as localized-drift
ground truth.

Standardization uses the warm-up prefix only: in (ts, ip) order, the first WARMUP records
give the mean and the (population) standard deviation of every feature, as for the other
real streams (exp_real.preprocess); a feature whose warm-up standard deviation is below
STD_FLOOR is centred and left unscaled. `standardize_warmup` is the single implementation
of this transformation. `main` applies it before writing the stream file, and the case
study (exp_gentd26.run_gentd26) and its timing run (run_all._bench) apply it again when
they read the file through `load_stream`. The map is fitted on the warm-up prefix of the
ordered stream, so applying it to a file whose features went through any positive affine
map per feature (for example the whole-trace z-scores written by earlier versions of this
script) gives the same features up to floating-point rounding.

Outputs (to --out):
  gentd26_stream.parquet  columns: ts, ip, f_duty, f_gpumem, f_mem (standardized by the
                          warm-up prefix), rows in (ts, ip) order
  gentd26_events.parquet  columns: ts, ip           (pipeline updates)

Usage: python3 gentd26_prep.py --raw ~/ocgb/data/gentd26 --out ~/ocgb/data
"""
import argparse
import os

import numpy as np
import pandas as pd

STREAM_FILE = "gentd26_stream.parquet"
EVENTS_FILE = "gentd26_events.parquet"
FEATS = ["f_duty", "f_gpumem", "f_mem"]
WARMUP = 5000          # records that initialise every system and fit the standardization
STD_FLOOR = 1e-6       # warm-up std below which a feature is centred but not scaled


def order_stream(df: pd.DataFrame) -> pd.DataFrame:
    """Rows in (ts, ip) order, the processing order of every GenTD26 experiment."""
    return df.sort_values(["ts", "ip"], kind="mergesort").reset_index(drop=True)


def standardize_warmup(X, warm_n: int = WARMUP):
    """Standardize the columns of X with the mean and population standard deviation of its
    first `warm_n` rows. Returns the transformed array and a description of the map."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not 1 <= warm_n <= len(X):
        raise ValueError(f"need a 2-D array with at least warm_n = {warm_n} rows, got {X.shape}")
    mu = X[:warm_n].mean(axis=0)
    sd = X[:warm_n].std(axis=0)
    flat = sd < STD_FLOOR
    Z = (X - mu) / np.where(flat, 1.0, sd)
    info = {"fit": "warm-up prefix", "warmup": int(warm_n), "ddof": 0,
            "input_mean": [float(v) for v in mu], "input_std": [float(v) for v in sd],
            "n_unscaled": int(np.count_nonzero(flat))}
    return np.ascontiguousarray(Z), info


def load_stream(data_root: str, warm_n: int = WARMUP):
    """The stream file in (ts, ip) order with its features standardized by the warm-up
    prefix (`standardize_warmup`), and the description of the map."""
    S = order_stream(pd.read_parquet(os.path.join(data_root, STREAM_FILE)))
    Z, info = standardize_warmup(S[FEATS].to_numpy(dtype=np.float64), warm_n)
    S = S.drop(columns=FEATS).assign(**{c: Z[:, j] for j, c in enumerate(FEATS)})
    return S[["ts", "ip"] + FEATS], info


def load_metric(path, name, bucket=60):
    df = pd.read_csv(path)
    ts_col = "timestamp_anon"
    df = df.rename(columns={"value": name})
    df["ts"] = (df[ts_col] // bucket * bucket).astype("int64")
    return df.groupby(["ts", "container_ip"], as_index=False)[name].mean()


def main(raw, out, bucket=60):
    duty = load_metric(os.path.join(raw, "pod_gpu_duty_cycle_anon.csv"), "f_duty", bucket)
    gmem = load_metric(os.path.join(raw, "pod_gpu_memory_used_bytes_anon.csv"), "f_gpumem", bucket)
    mem = load_metric(os.path.join(raw, "pod_memory_util_anon.csv"), "f_mem", bucket)
    df = duty.merge(gmem, on=["ts", "container_ip"], how="outer") \
             .merge(mem, on=["ts", "container_ip"], how="outer") \
             .sort_values(["ts", "container_ip"])
    # forward-fill per pod (metrics sampled on slightly different grids)
    df = df.set_index("container_ip").groupby(level=0).ffill().reset_index()
    df = df.dropna(subset=FEATS).rename(columns={"container_ip": "ip"})
    df = order_stream(df[["ts", "ip"] + FEATS])
    Z, info = standardize_warmup(df[FEATS].to_numpy(dtype=np.float64))
    df[FEATS] = Z

    ev = pd.read_csv(os.path.join(raw, "pipeline_update_latency_anon.csv"))
    ev = ev.rename(columns={"timestamp_anon": "ts", "container_ip": "ip"})[["ts", "ip"]]
    ev["ts"] = ev["ts"].astype("int64")
    ev = ev.sort_values("ts").reset_index(drop=True)

    os.makedirs(out, exist_ok=True)
    df.to_parquet(os.path.join(out, STREAM_FILE), index=False)
    ev.to_parquet(os.path.join(out, EVENTS_FILE), index=False)
    print(f"stream: {len(df)} rows, {df['ip'].nunique()} pods, "
          f"ts [{df['ts'].min()} .. {df['ts'].max()}]")
    print(f"standardization (first {info['warmup']} records): mean {info['input_mean']}, "
          f"std {info['input_std']}")
    print(f"events: {len(ev)} rows, {ev['ip'].nunique()} pods with updates")
    print(f"stream pods with >=1 update event: "
          f"{df['ip'].isin(set(ev['ip'])).groupby(df['ip']).any().sum() if len(df) else 0}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.expanduser("~/ocgb/data/gentd26"))
    ap.add_argument("--out", default=os.path.expanduser("~/ocgb/data"))
    ap.add_argument("--bucket", type=int, default=60)
    a = ap.parse_args()
    main(a.raw, a.out, a.bucket)
