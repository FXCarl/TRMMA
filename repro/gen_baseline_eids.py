#!/usr/bin/env python
"""Generate the sparse-point segment lists used by the TRMMA-Near ablation.

TRMMA's upstream repo loads ``data/<city>/test_{nn,mm}_eids.pkl`` for
``--eid_cate nn`` / ``mm`` but never ships a script that produces them.
This script builds the ``nn`` variant: for every GPS point kept by the sparse
sampling (traj.low_idx) it picks the nearest candidate segment, i.e. exactly
the "Nearest" source-segment strategy of the paper's TRMMA-Near ablation.

Output: data/<city>/test_nn_eids.pkl  (list per test trajectory of eid lists)
"""
import argparse
import os
import pickle

from tqdm import tqdm

from utils.map import RoadNetworkMapFull
from utils.mbr import MBR
from utils.spatial_func import SPoint

ZONE_RANGES = {
    "porto1": [41.1395, -8.6911, 41.1864, -8.5521],
    "porto3": [41.1395, -8.6911, 41.1864, -8.5521],
    "porto5": [41.1395, -8.6911, 41.1864, -8.5521],
    "porto2": [41.1395, -8.6911, 41.1864, -8.5521],
}


def nearest_eid(rn, lat, lng, search_dist=100):
    gps = SPoint(lat, lng)
    while True:
        mbr = MBR(lat - search_dist * 9.0e-6, lng - search_dist * 1.2e-5,
                  lat + search_dist * 9.0e-6, lng + search_dist * 1.2e-5)
        candis = rn.get_candidates(gps, mbr)
        if candis:
            return min(candis, key=lambda c: c.error).eid
        search_dist *= 2
        if search_dist > 5000:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="porto3")
    ap.add_argument("--test_file", default="")
    args = ap.parse_args()

    test_file = args.test_file or os.path.join("data", args.city, "test_output.pkl")
    rn = RoadNetworkMapFull(os.path.join("data", args.city, "roadnet"),
                            zone_range=ZONE_RANGES[args.city], unit_length=50)
    trajs = pickle.load(open(test_file, "rb"))

    eids_per_traj = []
    misses = 0
    for traj in tqdm(trajs, desc="nearest eids"):
        pts = traj.pt_list
        low_idx = [int(i) for i in traj.low_idx]
        seq = []
        last = None
        for i in low_idx:
            eid = nearest_eid(rn, pts[i].lat, pts[i].lng)
            if eid is None:
                misses += 1
                eid = last
            seq.append(eid)
            last = eid
        eids_per_traj.append(seq)

    out = os.path.join("data", args.city, "test_nn_eids.pkl")
    pickle.dump(eids_per_traj, open(out, "wb"))
    print("wrote %s  (%d trajectories, %d unresolved points)"
          % (out, len(eids_per_traj), misses))


if __name__ == "__main__":
    main()
