#!/usr/bin/env python
"""Print basic statistics of a prepared workspace (test split)."""
import argparse
import os
import pickle
import statistics as s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=["porto3", "porto5"])
    args = ap.parse_args()
    for city in args.cities:
        path = os.path.join("data", city, "test_output.pkl")
        if not os.path.exists(path):
            print(city, "missing", path)
            continue
        tr = pickle.load(open(path, "rb"))
        n = [len(t.pt_list) for t in tr]
        dur = [t.pt_list[-1].time - t.pt_list[0].time for t in tr]
        low = [len(t.low_idx) for t in tr]
        print("%s: test=%d avg_pts=%.1f avg_dur=%.0fs avg_sparse_pts=%.1f"
              % (city, len(tr), s.mean(n), s.mean(dur), s.mean(low)))


if __name__ == "__main__":
    main()
