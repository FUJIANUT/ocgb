"""GenTD26 preprocessing: pod state stream + drift ground truth.

Joins pod_gpu_duty_cycle / pod_gpu_memory_used_bytes / pod_memory_util on
(container_ip, timestamp bucket) into a time-ordered stream of pod state
vectors, and extracts per-container pipeline-update events as localized-drift
ground truth.

Outputs (to --out):
  gentd26_stream.parquet  columns: ts, ip, f_duty, f_gpumem, f_mem (z-scored)
  gentd26_events.parquet  columns: ts, ip           (pipeline updates)

Usage: python3 gentd26_prep.py --raw ~/ocgb/data/gentd26 --out ~/ocgb/data
"""
import argparse
import os

import numpy as np
import pandas as pd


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
    df = df.dropna(subset=["f_duty", "f_gpumem", "f_mem"]).rename(columns={"container_ip": "ip"})
    for c in ("f_duty", "f_gpumem", "f_mem"):
        mu, sd = df[c].mean(), df[c].std() + 1e-9
        df[c] = (df[c] - mu) / sd
    df = df[["ts", "ip", "f_duty", "f_gpumem", "f_mem"]].sort_values("ts").reset_index(drop=True)

    ev = pd.read_csv(os.path.join(raw, "pipeline_update_latency_anon.csv"))
    ev = ev.rename(columns={"timestamp_anon": "ts", "container_ip": "ip"})[["ts", "ip"]]
    ev["ts"] = ev["ts"].astype("int64")
    ev = ev.sort_values("ts").reset_index(drop=True)

    os.makedirs(out, exist_ok=True)
    df.to_parquet(os.path.join(out, "gentd26_stream.parquet"), index=False)
    ev.to_parquet(os.path.join(out, "gentd26_events.parquet"), index=False)
    print(f"stream: {len(df)} rows, {df['ip'].nunique()} pods, "
          f"ts [{df['ts'].min()} .. {df['ts'].max()}]")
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
