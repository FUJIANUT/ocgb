"""Job matrix and parallel driver for the OCGB experiments.

Every job is one call of a runner (`exp_synth`, `exp_real`, `exp_gentd26`, `exp_overhead`,
`exp_scale`, `exp_shell`); each call writes its own JSON file, so an interrupted batch is resumed by
running the same command again (finished jobs are skipped by the runners).

Usage
    python run_all.py --suite main gates --workers 8 --out ../results
    python run_all.py --list                      # print the suites and job counts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

SCENARIOS = [("mean", 2), ("mean", 8), ("var", 2), ("var", 8)]
REAL_STREAMS = ["elec2", "insects", "airlines", "yearbook16", "yearbook32", "yearbook64",
                "cifar10c_gaussian_noise", "cifar10c_fog"]
ALL_SYSTEMS = ("ocgb", "global", "perball", "static", "nexcp", "dtaci")

# OCGB variants studied in the ablations: name -> parameter overrides of the default.
GATE_VARIANTS = {
    "gate_geo": {"gate_mode": "geo"},                    # GEO gate only, projection allowed
    "gate_cold": {"gate_mode": "cold"},                  # never inherit
    "cold_fixed": {"cold_mode": "fixed"},                # fixed cold-start radius
    "geo_fixed": {"gate_mode": "geo", "cold_mode": "fixed"},
}
LIFECYCLE_VARIANTS = {
    "purity": {"split_mode": "purity"},
    "decay": {"death_mode": "decay"},
    "purity_decay": {"split_mode": "purity", "death_mode": "decay"},
}
SHRINK_VARIANTS = {"shrink": {"shrink_young": True}}
GOV_VARIANTS = {
    "gov_off": {"gov_mode": "off"},
    "gov_all": {"gov_mode": "all"},
    "gov_birth": {"gov_mode": "birth"},
    "gov_k4": {"gov_capacity": 4.0},
    "gov_k16": {"gov_capacity": 16.0},
    "gov_k32": {"gov_capacity": 32.0},
    "gov_r1": {"gov_rate": 1.0e-4},
    "gov_r10": {"gov_rate": 1.0e-3},
    "gov_single": {"gov_capacity": 0.0, "gov_rate": 0.0},     # one adaptive, rescalable ball
    "d1_nogrow": {"d1_growth": 1.0},
}
REAL_GOV = ("gov_off", "gov_all", "gov_single")
SENS_VARIANTS = {                       # step size; every other constant at its default
    "eta_005": {"eta": 0.005},
    "eta_01": {"eta": 0.01},
    "eta_05": {"eta": 0.05},
}


def _synth(kind, d, seed, drift, variant="default", overrides=None, ocgb_only=False):
    return {"runner": "synth", "kwargs": {
        "kind": kind, "d": d, "seed": seed, "drift": drift, "variant": variant,
        "overrides": overrides, "systems": ("ocgb",) if ocgb_only else ALL_SYSTEMS,
        "detectors": not ocgb_only, "probes": True, "curves": not ocgb_only}}


def _real(stream, seed, variant="default", overrides=None, ocgb_only=False):
    return {"runner": "real", "kwargs": {
        "stream": stream, "seed": seed, "variant": variant, "overrides": overrides,
        "systems": ("ocgb",) if ocgb_only else ALL_SYSTEMS, "probes": True,
        "curves": seed == 1 and not ocgb_only}}


def build_suite(name: str, seeds: int, real_seeds: int) -> list[dict]:
    S = range(1, seeds + 1)
    R = range(1, real_seeds + 1)
    jobs: list[dict] = []
    if name == "main":            # headline panel and the paired no-drift controls
        for s in S:
            for kind, d in SCENARIOS:
                jobs.append(_synth(kind, d, s, True))
                jobs.append(_synth(kind, d, s, False))
    elif name in ("gates", "lifecycle", "shrink", "gov", "sens"):
        table = {"gates": GATE_VARIANTS, "lifecycle": LIFECYCLE_VARIANTS,
                 "shrink": SHRINK_VARIANTS, "gov": GOV_VARIANTS, "sens": SENS_VARIANTS}[name]
        for vname, ov in table.items():
            for s in S:
                for kind, d in SCENARIOS:
                    jobs.append(_synth(kind, d, s, True, vname, ov, ocgb_only=True))
    elif name == "real":
        for s in R:
            for st in REAL_STREAMS:
                jobs.append(_real(st, s))
    elif name == "real_gov":
        for vname in REAL_GOV:
            for s in range(1, min(real_seeds, 5) + 1):
                for st in REAL_STREAMS:
                    jobs.append(_real(st, s, vname, GOV_VARIANTS[vname], ocgb_only=True))
    elif name == "gentd26":
        for s in R:
            jobs.append({"runner": "gentd26", "kwargs": {"seed": s}})
        for vname in REAL_GOV:
            for s in (1, 2, 3):
                jobs.append({"runner": "gentd26", "kwargs": {
                    "seed": s, "variant": vname, "overrides": GOV_VARIANTS[vname],
                    "systems": ()}})
    elif name == "overhead":
        for s in (1, 2, 3):
            for m in (1, 2, 4, 8, 16, 32, 64, 128, 256):      # alive balls, d = 8
                jobs.append({"runner": "scale", "kwargs": {"m": m, "d": 8, "seed": s}})
            for d in (2, 32, 128, 512):                       # dimension, 8 balls
                jobs.append({"runner": "scale", "kwargs": {"m": 8, "d": d, "seed": s}})
        jobs.append({"runner": "length", "kwargs": {"T": 1000000, "d": 8, "seed": 1}})
        for st in REAL_STREAMS + ["gentd26", "synth_mean_d2", "synth_mean_d8", "synth_var_d2",
                                  "synth_var_d8"]:
            jobs.append({"runner": "bench", "kwargs": {"stream": st, "seed": 1}})
    elif name == "shell":
        jobs.append({"runner": "shell", "kwargs": {"name": "periodic", "seed": 0}})
        for s in S:
            jobs.append({"runner": "shell", "kwargs": {"name": "annulus", "seed": s}})
            jobs.append({"runner": "shell", "kwargs": {"name": "cluster", "seed": s}})
            jobs.append({"runner": "ring", "kwargs": {"seed": s}})
    else:
        raise ValueError(f"unknown suite {name}")
    return jobs


SUITES = ["main", "gates", "lifecycle", "shrink", "gov", "sens", "real", "real_gov", "gentd26",
          "shell", "overhead"]
SERIAL_SUITES = {"overhead"}      # timing jobs must not share cores with other jobs


def _ring(seed, out, ring_radius=0.9):
    """Core-plus-ring stream whose ring lies inside the reach of the core ball."""
    import exp_shell as es
    path = os.path.join(out, f"shell_ring_s{seed}.json")
    if os.path.exists(path):
        return
    res = dict(es.run_annulus(seed, ring_radius=ring_radius))
    res["seed"], res["name"] = seed, "ring"
    os.makedirs(out, exist_ok=True)
    from exp_common import to_jsonable
    with open(path + ".tmp", "w") as f:
        json.dump(to_jsonable(res), f)
    os.replace(path + ".tmp", path)


def _bench(stream, seed, out, data_root):
    """Time OCGB with the default parameters on one evaluation stream (no metrics)."""
    import numpy as np
    from exp_overhead import bench_stream_array
    if stream.startswith("synth_"):
        from exp_common import make_stream
        _, kind, dd = stream.split("_")
        X, warm = make_stream(60000, int(dd[1:]), seed=seed, kind=kind)[0], 1000
    elif stream == "gentd26":
        import pandas as pd
        from exp_real import default_data_root
        root = data_root or default_data_root()
        S = pd.read_parquet(os.path.join(root, "gentd26_stream.parquet"))
        S = S.sort_values(["ts", "ip"], kind="mergesort")
        X, warm = S[["f_duty", "f_gpumem", "f_mem"]].to_numpy(float), 5000
    else:
        from exp_real import load_stream, preprocess
        raw = load_stream(stream, data_root)
        X, warm = preprocess(raw["X"], raw["warm_n"], raw["pca_dim"], seed)[0], raw["warm_n"]
    bench_stream_array(np.asarray(X, float), warm, None, seed, f"stream_{stream}", out=out)


def run_job(args):
    job, out, data_root = args
    t0 = time.time()
    try:
        kw = dict(job["kwargs"])
        r = job["runner"]
        if r == "synth":
            from exp_synth import run_synth
            run_synth(out=os.path.join(out, "synth"), **kw)
        elif r == "real":
            from exp_real import run_real
            run_real(out=os.path.join(out, "real"), data_root=data_root, **kw)
        elif r == "gentd26":
            from exp_gentd26 import run_gentd26
            run_gentd26(out=os.path.join(out, "gentd26"), data_root=data_root, **kw)
        elif r == "scale":
            from exp_scale import bench_balls
            bench_balls(out=os.path.join(out, "overhead"), **kw)
        elif r == "length":
            from exp_scale import bench_length
            bench_length(out=os.path.join(out, "overhead"), **kw)
        elif r == "shell":
            from exp_shell import run_shell
            run_shell(out=os.path.join(out, "shell"), **kw)
        elif r == "bench":
            _bench(out=os.path.join(out, "overhead"), data_root=data_root, **kw)
        elif r == "ring":
            _ring(out=os.path.join(out, "shell"), **kw)
        else:
            raise ValueError(r)
        return {"job": job, "ok": True, "s": round(time.time() - t0, 1)}
    except Exception:
        return {"job": job, "ok": False, "s": round(time.time() - t0, 1),
                "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="+", default=[], choices=SUITES)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--real-seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "results"))
    ap.add_argument("--data", default=None)
    ap.add_argument("--limit", type=int, default=None, help="run only the first N jobs of each suite")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for s in SUITES:
            print(f"{s:10s} {len(build_suite(s, a.seeds, a.real_seeds)):5d} jobs")
        return
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "run_all.log")
    failures = 0
    for suite in a.suite:
        jobs = build_suite(suite, a.seeds, a.real_seeds)[:a.limit]
        workers = 1 if suite in SERIAL_SUITES else a.workers
        print(f"[{time.strftime('%H:%M:%S')}] suite {suite}: {len(jobs)} jobs, "
              f"{workers} workers", flush=True)
        t0 = time.time()
        with Pool(workers, maxtasksperchild=4) as pool:
            for i, res in enumerate(pool.imap_unordered(
                    run_job, [(j, a.out, a.data) for j in jobs]), 1):
                with open(log_path, "a") as f:
                    f.write(json.dumps({"suite": suite, **res}, default=str) + "\n")
                if not res["ok"]:
                    failures += 1
                    print(f"FAILED {res['job']}\n{res['error']}", flush=True)
                if i % 20 == 0 or i == len(jobs):
                    print(f"[{time.strftime('%H:%M:%S')}] {suite}: {i}/{len(jobs)} done "
                          f"({time.time() - t0:.0f}s)", flush=True)
    print(f"finished; failures: {failures}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
