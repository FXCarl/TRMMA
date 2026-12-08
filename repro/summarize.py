#!/usr/bin/env python
"""Collect every repro/results/state_*.json into one Markdown/CSV summary.

Usage:
    python repro/summarize.py            # markdown to stdout
    python repro/summarize.py --csv      # csv to stdout
"""
import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METRIC_KEYS = ["recall", "precision", "f1", "acc", "mae", "rmse"]


def pct(x):
    return "%.2f" % (100.0 * x)


def num(x):
    return "%.1f" % x


def rows():
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "repro", "results", "state_*.json"))):
        tag = os.path.basename(path)[len("state_"):-len(".json")]
        with open(path, "r", encoding="utf-8") as f:
            st = json.load(f)
        mma = st.get("mma", {}).get("metrics_recall_precision_f1_acc")
        if mma:
            out.append({
                "tag": tag, "stage": "MMA (map matching)",
                "metrics": mma + [None, None],
            })
        base = st.get("baseline", {}).get("metrics_recall_precision_f1_acc_mae_rmse")
        if base:
            out.append({"tag": tag, "stage": "Linear baseline", "metrics": base})
        tr = st.get("trmma", {}).get("metrics_recall_precision_f1_acc_mae_rmse")
        if tr:
            out.append({"tag": tag, "stage": "TRMMA (da/gps2seg)", "metrics": tr})
        for key, vals in (st.get("ablation") or {}).items():
            out.append({"tag": tag, "stage": "TRMMA ablation " + key, "metrics": vals})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    data = rows()
    if args.csv:
        print("tag,stage,recall,precision,f1,acc,mae,rmse")
        for r in data:
            print("%s,%s,%s" % (r["tag"], r["stage"],
                                ",".join("" if v is None else "%.6f" % v for v in r["metrics"])))
        return
    print("| 实验 | 阶段 | Recall | Precision | F1 | Accuracy | MAE(m) | RMSE(m) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in data:
        m = r["metrics"]
        cells = []
        for i, v in enumerate(m):
            if v is None:
                cells.append("-")
            else:
                cells.append(pct(v) if i < 4 else num(v))
        print("| %s | %s | %s |" % (r["tag"], r["stage"], " | ".join(cells)))


if __name__ == "__main__":
    main()
