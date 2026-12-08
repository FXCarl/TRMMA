#!/usr/bin/env python
"""End-to-end reproduction driver for TRMMA on a synthetic Porto-like dataset.

Stage list:
    data      generate map + trajectories (repro/gen_porto_synthetic.py)
    prepare   prepare_workspace.py -> roadnet/, *.pkl
    mma       train_mma.py + infer_mma.py
    trmma     train_trmma.py + infer_trmma.py
    baseline  linear-interpolation reference (repro/eval_linear_baseline.py)
    all       data + prepare + mma + trmma

Every stage is logged under repro/logs/ and model directories are tracked in
repro/results/state.json so that later stages can find the newest checkpoint.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe") if os.name == "nt" \
    else os.path.join(ROOT, ".venv", "bin", "python")
STATE_PATH = os.path.join(ROOT, "repro", "results", "state.json")
LOG_DIR = os.path.join(ROOT, "repro", "logs")


def set_tag(tag):
    """Each experiment (dataset + keep ratio) keeps its own state + log prefix."""
    global STATE_PATH, LOG_DIR
    if tag:
        STATE_PATH = os.path.join(ROOT, "repro", "results", "state_%s.json" % tag)
        LOG_DIR = os.path.join(ROOT, "repro", "logs", tag)


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def run(cmd, tag):
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, tag + ".log")
    print("\n>>> " + " ".join(cmd))
    print("    log: " + log_path)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        tail = []
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            tail.append(line)
            tail = tail[-30:]
        rc = proc.wait()
    elapsed = time.time() - t0
    if rc != 0:
        raise RuntimeError("stage '%s' failed with code %d; tail:\n%s"
                           % (tag, rc, "".join(tail)))
    print("<<< %s done in %.1fs" % (tag, elapsed))
    return log_path, elapsed


def newest(pattern):
    paths = sorted(glob.glob(pattern), key=os.path.getmtime)
    return paths[-1] if paths else None


def parse_last_floats(log_path, n):
    """Return the last line that consists of exactly n whitespace-separated floats."""
    vals = None
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == n:
                try:
                    vals = [float(x) for x in parts]
                except ValueError:
                    continue
    return vals


def stage_data(args, state):
    out = os.path.join(ROOT, "data", args.city)
    cmd = [PY, "-u", os.path.join("repro", "gen_porto_synthetic.py"),
           "--out", os.path.join("data", args.city),
           "--n_train", str(args.n_train), "--n_valid", str(args.n_valid),
           "--n_test", str(args.n_test), "--spacing", str(args.spacing),
           "--low_ratios", args.low_ratios,
           "--seed", str(args.seed)]
    log, secs = run(cmd, "01_generate_data")
    state["data"] = {"dir": out, "n_train": args.n_train,
                     "n_valid": args.n_valid, "n_test": args.n_test,
                     "seed": args.seed, "spacing": args.spacing,
                     "seconds": round(secs, 1)}
    save_state(state)


def stage_prepare(args, state):
    base = args.reuse_from or os.path.join("data", args.city)
    cmd = [PY, "-u", "prepare_workspace.py",
           "--workspace", os.path.join("data", args.city),
           "--map_dir", os.path.join(base, "map"),
           "--ori_dir", os.path.join(base, "src"),
           "--scale", "100", "-utc", "1", "-low_cate", str(args.low_cate)]
    log, secs = run(cmd, "02_prepare_workspace")
    state["prepare"] = {"seconds": round(secs, 1), "low_cate": args.low_cate,
                        "reuse_from": base}
    save_state(state)


def stage_mma_train(args, state):
    cmd = [PY, "-u", "train_mma.py", "--city", args.city,
           "--keep_ratio", str(args.keep_ratio), "--attn_flag",
           "--hid_dim", "64", "--transformer_layers", "2", "--direction_flag",
           "--candi_size", "10", "--gpu_id", "0", "--epochs", str(args.mma_epochs),
           "--batch_size", str(args.mma_batch), "--num_worker", "0", "--train_flag"]
    log, secs = run(cmd, "03_train_mma")
    path = newest(os.path.join(ROOT, "model", "TRMMA", args.city, "MMA_*"))
    if not path:
        raise RuntimeError("MMA model directory not found")
    state["mma"] = {"dir": path, "epochs": args.mma_epochs,
                    "batch_size": args.mma_batch, "seconds": round(secs, 1)}
    save_state(state)
    return path


def stage_mma_infer(args, state):
    path = state.get("mma", {}).get("dir")
    if not path:
        path = newest(os.path.join(ROOT, "model", "TRMMA", args.city, "MMA_*"))
    if not path:
        raise RuntimeError("run mma training first")
    cmd = [PY, "-u", "infer_mma.py", "--city", args.city,
           "--keep_ratio", str(args.keep_ratio), "--attn_flag",
           "--hid_dim", "64", "--transformer_layers", "2", "--direction_flag",
           "--candi_size", "10", "--gpu_id", "0", "--epochs", str(args.mma_epochs),
           "--batch_size", str(args.mma_batch), "--num_worker", "0",
           "--test_flag", "--model_old_path", path]
    log, secs = run(cmd, "04_infer_mma")
    metrics = parse_last_floats(log, 4)
    state["mma"]["infer_seconds"] = round(secs, 1)
    state["mma"]["metrics_recall_precision_f1_acc"] = metrics
    save_state(state)
    return metrics


def stage_trmma_train(args, state):
    cmd = [PY, "-u", "train_trmma.py", "--city", args.city,
           "--keep_ratio", str(args.keep_ratio), "--tf_ratio", "1",
           "--lambda1", "10", "--lambda2", "5", "--hid_dim", "64",
           "--transformer_layers", "4", "--gpu_id", "0",
           "--epochs", str(args.trmma_epochs), "--batch_size", str(args.trmma_batch),
           "--num_worker", "0", "--da_route_flag", "--gps_flag", "--train_flag"]
    log, secs = run(cmd, "05_train_trmma")
    path = newest(os.path.join(ROOT, "model", "TRMMA", args.city, "TR_*"))
    if not path:
        raise RuntimeError("TRMMA model directory not found")
    state["trmma"] = {"dir": path, "epochs": args.trmma_epochs,
                      "batch_size": args.trmma_batch, "seconds": round(secs, 1)}
    save_state(state)
    return path


def stage_trmma_infer(args, state, eid_cate=None, planner=None, tag=None):
    eid_cate = eid_cate or args.eid_cate
    planner = planner or args.planner
    mma_dir = state.get("mma", {}).get("dir")
    tr_dir = state.get("trmma", {}).get("dir") or \
        newest(os.path.join(ROOT, "model", "TRMMA", args.city, "TR_*"))
    if not mma_dir or not tr_dir:
        raise RuntimeError("run mma and trmma training first")
    inferred = os.path.join(mma_dir, "infer_output.pkl")
    if eid_cate == "gps2seg" and not os.path.exists(inferred):
        raise RuntimeError("missing MMA inference output: " + inferred)
    cmd = [PY, "-u", "infer_trmma.py", "--city", args.city,
           "--keep_ratio", str(args.keep_ratio), "--tf_ratio", "1",
           "--lambda1", "10", "--lambda2", "5", "--hid_dim", "64",
           "--transformer_layers", "4", "--gpu_id", "0",
           "--batch_size", str(args.trmma_batch), "--num_worker", "0",
           "--da_route_flag", "--gps_flag", "--test_flag",
           "--eid_cate", eid_cate, "--planner", planner,
           "--inferred_seg_path", inferred, "--model_old_path", tr_dir]
    log_tag = tag or "06_infer_trmma"
    log, secs = run(cmd, log_tag)
    metrics = parse_last_floats(log, 6)
    key = "%s_%s" % (eid_cate, planner)
    state.setdefault("trmma_infer", {})[key] = {
        "seconds": round(secs, 1),
        "metrics_recall_precision_f1_acc_mae_rmse": metrics}
    if key == "%s_%s" % (args.eid_cate, args.planner):
        state["trmma"]["infer_seconds"] = round(secs, 1)
        state["trmma"]["metrics_recall_precision_f1_acc_mae_rmse"] = metrics
    save_state(state)
    return metrics


def stage_baseline(args, state):
    out = os.path.join("repro", "results", "linear_baseline_%s.pkl" % args.city)
    cmd = [PY, "-u", "-m", "repro.eval_linear_baseline", "--city", args.city,
           "--test_file", os.path.join("data", args.city, "test_output.pkl"),
           "--out", out]
    log, secs = run(cmd, "07_linear_baseline")
    metrics = parse_last_floats(log, 6)
    state["baseline"] = {"seconds": round(secs, 1),
                         "metrics_recall_precision_f1_acc_mae_rmse": metrics}
    save_state(state)
    return metrics


def stage_ablate(args, state):
    """Inference-time ablations: source-segment strategy x routing planner."""
    combos = [("gps2seg", "da"), ("gps2seg", "time"), ("gps2seg", "length"),
              ("nn", "da")]
    state.setdefault("ablation", {})
    for eid, planner in combos:
        metrics = stage_trmma_infer(args, state, eid_cate=eid, planner=planner,
                                    tag="08_ablate_%s_%s" % (eid, planner))
        state["ablation"]["%s_%s" % (eid, planner)] = metrics
        save_state(state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all",
                   choices=["data", "prepare", "mma_train", "mma_infer",
                            "trmma_train", "trmma_infer", "baseline", "ablate", "all"])
    p.add_argument("--tag", default="", help="experiment tag -> results/state_<tag>.json")
    p.add_argument("--city", default="porto1")
    p.add_argument("--n_train", type=int, default=6000)
    p.add_argument("--n_valid", type=int, default=800)
    p.add_argument("--n_test", type=int, default=800)
    p.add_argument("--spacing", type=float, default=160.0)
    p.add_argument("--low_ratios", default="0.1,0.3,0.5,0.7,0.9")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--low_cate", type=int, default=0)
    p.add_argument("--keep_ratio", type=float, default=0.1)
    p.add_argument("--mma_epochs", type=int, default=20)
    p.add_argument("--mma_batch", type=int, default=256)
    p.add_argument("--trmma_epochs", type=int, default=15)
    p.add_argument("--trmma_batch", type=int, default=128)
    p.add_argument("--eid_cate", default="gps2seg")
    p.add_argument("--planner", default="da")
    p.add_argument("--reuse_from", default="", help="reuse map/ + src/ from this dataset dir")
    args = p.parse_args()
    set_tag(args.tag)

    if not os.path.exists(PY):
        raise SystemExit("python interpreter missing: " + PY)
    state = load_state()
    t0 = time.time()
    stages = [args.stage] if args.stage != "all" else \
        ["data", "prepare", "mma_train", "mma_infer", "trmma_train", "trmma_infer"]
    for s in stages:
        if s == "data":
            stage_data(args, state)
        elif s == "prepare":
            stage_prepare(args, state)
        elif s == "mma_train":
            stage_mma_train(args, state)
        elif s == "mma_infer":
            stage_mma_infer(args, state)
        elif s == "trmma_train":
            stage_trmma_train(args, state)
        elif s == "trmma_infer":
            stage_trmma_infer(args, state)
        elif s == "baseline":
            stage_baseline(args, state)
        elif s == "ablate":
            stage_ablate(args, state)
    print("\nAll requested stages finished in %.1fs" % (time.time() - t0))
    print(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
