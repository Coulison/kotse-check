#!/usr/bin/env python3
"""
mAP@0.5 and mAP@0.5:0.95 from the app's detections.csv, aligned with the Ultralytics style:
  - per class, detections sorted by confidence, greedy one-to-one matching at each IoU threshold
  - 101-point interpolated AP, averaged over classes that have ground truth
  - repeated passes over the same image (benchmark sweeps log images many times) are removed first

Usage:
  python tools/evaluate_map.py --detections runs/run_xxx/detections.csv --labels path/to/yolo_labels/ [--out map.json]
Needs: numpy, pandas, and tools/evaluate_predictions.py in the same folder.
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_predictions import load_ground_truth, compute_iou, CLASS_NAMES

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def dedupe_first_pass(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the first logged pass per image. A new pass starts where det_idx restarts at 0."""
    df = df.reset_index(drop=True)
    pass_no = (df["det_idx"] == 0).groupby(df["image_id"].astype(str)).cumsum()
    return df[pass_no == 1].copy()


def ap_101(recall, precision):
    # Add the standard (recall=0, precision=1) and terminal (recall=1,
    # precision=0) points before forming the precision envelope. Without
    # the leading point, np.interp uses the first measured recall/precision
    # for recall values below the first TP and can distort the 101-point AP.
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    # COCO/Ultralytics-style 101-point interpolation samples the maximum
    # precision at recall >= each threshold, then takes the arithmetic mean.
    sampled = np.array([mpre[mrec >= threshold].max() if np.any(mrec >= threshold) else 0.0
                        for threshold in x])
    return float(sampled.mean())


def evaluate(df: pd.DataFrame, gt_by_image: dict):
    per_class = {}
    for cls in range(len(CLASS_NAMES)):
        n_gt = sum(1 for boxes in gt_by_image.values() for b in boxes if b["class_id"] == cls)
        if n_gt == 0:
            continue
        dets = df[df["class_id"] == cls].sort_values("confidence", ascending=False)
        # IoU of every detection with the same-class GT boxes of its image, computed once
        det_info = []
        for _, d in dets.iterrows():
            img = str(d["image_id"])
            gts = [(i, b["box"]) for i, b in enumerate(gt_by_image.get(img, [])) if b["class_id"] == cls]
            box = [d["x1"], d["y1"], d["x2"], d["y2"]]
            det_info.append((img, [(i, compute_iou(box, g)) for i, g in gts]))
        aps = []
        for t in IOU_THRESHOLDS:
            used = set()
            tp = np.zeros(len(det_info))
            for k, (img, ious) in enumerate(det_info):
                best, bi = 0.0, -1
                for gi, v in ious:
                    if (img, gi) in used:
                        continue
                    if v > best:
                        best, bi = v, gi
                if bi >= 0 and best >= t:
                    tp[k] = 1.0
                    used.add((img, bi))
            ctp = np.cumsum(tp)
            cfp = np.cumsum(1.0 - tp)
            recall = ctp / n_gt if len(tp) else np.zeros(0)
            precision = ctp / np.maximum(ctp + cfp, 1e-12) if len(tp) else np.zeros(0)
            aps.append(ap_101(recall, precision))
        per_class[cls] = {
            "name": CLASS_NAMES[cls],
            "gt": n_gt,
            "detections": len(det_info),
            "ap50": aps[0],
            "ap50_95": float(np.mean(aps)),
        }
    maps = {
        "map50": float(np.mean([v["ap50"] for v in per_class.values()])) if per_class else 0.0,
        "map50_95": float(np.mean([v["ap50_95"] for v in per_class.values()])) if per_class else 0.0,
    }
    return per_class, maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detections", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--keep-duplicates", action="store_true", help="do not remove repeated passes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    # Image IDs are filename stems; read as strings so numeric-looking stems
    # such as "000015" retain their leading zeroes and match label filenames.
    df = pd.read_csv(a.detections, dtype={"image_id": str})
    n_raw = len(df)
    if not a.keep_duplicates:
        df = dedupe_first_pass(df)
    gt = load_ground_truth(a.labels, df)
    n_imgs_det = df["image_id"].astype(str).nunique()
    per_class, maps = evaluate(df, gt)

    print(f"rows: {n_raw} raw -> {len(df)} after dedupe | images with detections: {n_imgs_det} | label files: {len(gt)}")
    print(f"{'class':<14}{'GT':>6}{'dets':>8}{'AP50':>8}{'AP50-95':>9}")
    for v in per_class.values():
        print(f"{v['name']:<14}{v['gt']:>6}{v['detections']:>8}{v['ap50']:>8.3f}{v['ap50_95']:>9.3f}")
    print(f"{'ALL':<14}{'':>6}{'':>8}{maps['map50']:>8.3f}{maps['map50_95']:>9.3f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"rows_raw": n_raw, "rows_used": len(df), "per_class": per_class, **maps}, f, indent=2)


if __name__ == "__main__":
    main()
