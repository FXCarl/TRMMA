#!/usr/bin/env python
"""Linear-interpolation baseline for the TRMMA synthetic benchmark.

For each test trajectory we keep the same sparse observations as TRMMA
(traj.low_idx), linearly interpolate latitude/longitude at the missing
timestamps, snap each interpolated point to the nearest road segment, and
evaluate with the repository's own calc_metrics (Recall/Precision/F1/Acc/MAE/RMSE).

This is not part of the upstream code; it is added only to give the reproduction
a reference point that does not depend on any trained model.
"""
import argparse
import os
import pickle

import numpy as np
from tqdm import tqdm

from utils.evaluation_utils import calc_metrics, toseq
from utils.map import RoadNetworkMapFull
from utils.mbr import MBR
from utils.spatial_func import SPoint, distance, project_pt_to_road

ZONE_RANGES = {
    "porto1": [41.1395, -8.6911, 41.1864, -8.5521],
    "porto2": [41.1395, -8.6911, 41.1864, -8.5521],
    "porto3": [41.1395, -8.6911, 41.1864, -8.5521],
    "porto5": [41.1395, -8.6911, 41.1864, -8.5521],
}


def interp_point(pts, low_idx, i):
    """Linear interpolation of (lat, lng) at index i using time fraction."""
    lo = max(j for j in low_idx if j < i)
    hi = min(j for j in low_idx if j > i)
    t0, t1, ti = pts[lo].time, pts[hi].time, pts[i].time
    f = 0.0 if t1 == t0 else (ti - t0) / (t1 - t0)
    lat = pts[lo].lat + f * (pts[hi].lat - pts[lo].lat)
    lng = pts[lo].lng + f * (pts[hi].lng - pts[lo].lng)
    return lat, lng


def nearest_seg(rn, lat, lng, search_dist=100):
    """Pick the closest candidate edge around a GPS point."""
    gps = SPoint(lat, lng)
    while True:
        mbr = MBR(lat - search_dist * 9.0e-6, lng - search_dist * 1.2e-5,
                  lat + search_dist * 9.0e-6, lng + search_dist * 1.2e-5)
        candis = rn.get_candidates(gps, mbr)
        if candis:
            break
        search_dist *= 2
        if search_dist > 5000:
            return None, None, None
    best = min(candis, key=lambda c: c.error)
    projected, rate, dist = project_pt_to_road(rn, gps, best.eid)
    return [projected.lat, projected.lng], best.eid, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="porto1")
    ap.add_argument("--test_file", default="data/porto1/test_output.pkl")
    ap.add_argument("--out", default="repro/results/linear_baseline.pkl")
    args = ap.parse_args()

    zone_range = ZONE_RANGES[args.city]
    rn = RoadNetworkMapFull(os.path.join("data", args.city, "roadnet"),
                            zone_range=zone_range, unit_length=50)
    trajs = pickle.load(open(args.test_file, "rb"))

    results = []
    for traj in tqdm(trajs, desc="linear baseline"):
        pts = traj.pt_list
        low_idx = [int(i) for i in traj.low_idx]
        pred_gps, pred_seg = [], []
        for i in range(len(pts)):
            if i in low_idx:
                candi = pts[i].data["candi_pt"]
                pred_gps.append([candi.lat, candi.lng])
                pred_seg.append(candi.eid)
            else:
                lat, lng = interp_point(pts, low_idx, i)
                gps, eid, _ = nearest_seg(rn, lat, lng)
                if eid is None:
                    # fall back to the previous observed point
                    candi = pts[low_idx[0]].data["candi_pt"]
                    gps, eid = [candi.lat, candi.lng], candi.eid
                pred_gps.append(gps)
                pred_seg.append(eid)
        trg_gps = [[p.data["candi_pt"].lat, p.data["candi_pt"].lng] for p in pts]
        trg_id = [p.data["candi_pt"].eid for p in pts]
        results.append([pred_gps, pred_seg, trg_gps, trg_id])

    metrics = []
    for pred_gps, pred_seg, trg_gps, trg_id in results:
        metrics.append(calc_metrics(pred_seg, pred_gps, trg_id, trg_gps))
    arr = np.array(metrics)
    mean = arr.mean(axis=0)
    print("Linear baseline  Recall %.5f  Precision %.5f  F1 %.5f  Acc %.5f  MAE %.5f  RMSE %.5f"
          % tuple(mean))
    print("%.6f %.6f %.6f %.6f %.6f %.6f" % tuple(mean))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pickle.dump({"results": results, "metrics": metrics, "mean": mean.tolist()},
                open(args.out, "wb"))


if __name__ == "__main__":
    main()
