#!/usr/bin/env python3
"""
Evaluate car damage predictions against YOLO-format ground truth annotations.

Matching rule:
  For each image and class:
  - Detections sorted by descending confidence.
  - Each detection is greedily matched to the ground truth box with highest IoU >= 0.50.
  - Ground truth boxes can only be matched once (one-to-one).
  - Unmatched detections are False Positives; unmatched ground truth boxes are False Negatives.

Usage:
  python tools/evaluate_predictions.py --detections runs/run_xxx/detections.csv --labels path/to/labels/ [--conf 0.35]
  python tools/evaluate_predictions.py --detections app_det.csv --reference pytorch_det.csv
"""

import argparse
import glob
import os
import sys

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Error: pandas and numpy are required. Install with: pip install pandas numpy")
    sys.exit(1)

CLASS_NAMES = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]


def compute_iou(boxA, boxB):
    # box: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH

    areaA = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    union = areaA + areaB - interArea
    return interArea / union if union > 0 else 0.0


def load_ground_truth(labels_dir: str, detections_df: pd.DataFrame):
    """
    Loads YOLO label files (.txt: class cx cy w h, normalized)
    and converts to pixel coordinates using img_w and img_h from detections_df.
    """
    image_sizes = {}
    for _, row in detections_df.iterrows():
        img_id = str(row["image_id"])
        if img_id not in image_sizes:
            image_sizes[img_id] = (float(row["img_w"]), float(row["img_h"]))

    gt_by_image = {}
    all_label_files = glob.glob(os.path.join(labels_dir, "*.txt"))

    for fpath in all_label_files:
        img_id = os.path.splitext(os.path.basename(fpath))[0]
        boxes = []
        with open(fpath, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    cx = float(parts[1])
                    cy = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])

                    img_w, img_h = image_sizes.get(img_id, (640.0, 640.0))
                    # Convert normalized cx,cy,w,h to pixel x1,y1,x2,y2
                    abs_cx = cx * img_w
                    abs_cy = cy * img_h
                    abs_w = w * img_w
                    abs_h = h * img_h
                    x1 = abs_cx - abs_w / 2.0
                    y1 = abs_cy - abs_h / 2.0
                    x2 = abs_cx + abs_w / 2.0
                    y2 = abs_cy + abs_h / 2.0

                    boxes.append({
                        "class_id": cls_id,
                        "box": [x1, y1, x2, y2]
                    })
        gt_by_image[img_id] = boxes

    return gt_by_image


def evaluate_ap50(detections_df: pd.DataFrame, gt_by_image: dict, iou_threshold=0.5):
    """
    Computes all-point interpolated AP50 per class.
    """
    classes = sorted(detections_df["class_id"].unique())
    results = {}

    for cls in classes:
        cls_name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"class_{cls}"
        total_gt = sum(1 for boxes in gt_by_image.values() for b in boxes if b["class_id"] == cls)

        # Filter detections for this class
        cls_dets = detections_df[detections_df["class_id"] == cls].sort_values("confidence", ascending=False)

        tp = np.zeros(len(cls_dets))
        fp = np.zeros(len(cls_dets))

        matched_gt = {img_id: set() for img_id in gt_by_image}

        for det_idx, (_, det) in enumerate(cls_dets.iterrows()):
            img_id = str(det["image_id"])
            det_box = [det["x1"], det["y1"], det["x2"], det["y2"]]

            gt_boxes = gt_by_image.get(img_id, [])
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gt_boxes):
                if gt["class_id"] != cls:
                    continue
                if gt_idx in matched_gt[img_id]:
                    continue
                iou = compute_iou(det_box, gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx != -1:
                tp[det_idx] = 1.0
                matched_gt[img_id].add(best_gt_idx)
            else:
                fp[det_idx] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)

        recalls = cum_tp / total_gt if total_gt > 0 else np.zeros_like(cum_tp)
        precisions = cum_tp / (cum_tp + cum_fp) if len(cum_tp) > 0 else np.zeros_like(cum_tp)

        # All-point interpolation AP
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])

        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

        results[cls] = {
            "name": cls_name,
            "total_gt": total_gt,
            "total_det": len(cls_dets),
            "ap50": ap
        }

    return results


def evaluate_at_threshold(detections_df: pd.DataFrame, gt_by_image: dict, conf_thr=0.35, iou_thr=0.5):
    """
    Evaluates Precision, Recall, F1 and Image-Level accuracy at a fixed confidence threshold.
    """
    sub_df = detections_df[detections_df["confidence"] >= conf_thr]

    total_tp = 0
    total_fp = 0
    total_gt = 0

    per_class = {}
    classes = list(range(len(CLASS_NAMES)))

    for cls in classes:
        cls_name = CLASS_NAMES[cls]
        cls_gt_count = sum(1 for boxes in gt_by_image.values() for b in boxes if b["class_id"] == cls)
        cls_dets = sub_df[sub_df["class_id"] == cls].sort_values("confidence", ascending=False)

        tp = 0
        fp = 0
        matched_gt = {img_id: set() for img_id in gt_by_image}

        for _, det in cls_dets.iterrows():
            img_id = str(det["image_id"])
            det_box = [det["x1"], det["y1"], det["x2"], det["y2"]]
            gt_boxes = gt_by_image.get(img_id, [])

            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(gt_boxes):
                if gt["class_id"] != cls or gt_idx in matched_gt[img_id]:
                    continue
                iou = compute_iou(det_box, gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_thr and best_gt_idx != -1:
                tp += 1
                matched_gt[img_id].add(best_gt_idx)
            else:
                fp += 1

        fn = cls_gt_count - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / cls_gt_count if cls_gt_count > 0 else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

        per_class[cls] = {
            "name": cls_name,
            "tp": tp, "fp": fp, "fn": fn, "gt": cls_gt_count,
            "precision": p, "recall": r, "f1": f1
        }
        total_tp += tp
        total_fp += fp
        total_gt += cls_gt_count

    # Image-level evaluation:
    # 1. Damage recall: fraction of images with at least 1 GT object that have at least 1 TP detection
    damaged_images = [img_id for img_id, boxes in gt_by_image.items() if len(boxes) > 0]
    damaged_detected = 0

    for img_id in damaged_images:
        dets = sub_df[sub_df["image_id"] == img_id]
        gt_boxes = gt_by_image[img_id]
        has_tp = False
        for _, d in dets.iterrows():
            for gt in gt_boxes:
                if d["class_id"] == gt["class_id"] and compute_iou([d["x1"], d["y1"], d["x2"], d["y2"]], gt["box"]) >= iou_thr:
                    has_tp = True
                    break
            if has_tp:
                break
        if has_tp:
            damaged_detected += 1

    img_recall = damaged_detected / len(damaged_images) if damaged_images else 0.0

    # 2. False alarm rate on undamaged cars (empty label files)
    undamaged_images = [img_id for img_id, boxes in gt_by_image.items() if len(boxes) == 0]
    false_alarm_images = 0
    for img_id in undamaged_images:
        dets = sub_df[sub_df["image_id"] == img_id]
        if not dets.empty:
            false_alarm_images += 1

    false_alarm_rate = false_alarm_images / len(undamaged_images) if undamaged_images else 0.0

    overall_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_r = total_tp / total_gt if total_gt > 0 else 0.0
    overall_f1 = (2 * overall_p * overall_r) / (overall_p + overall_r) if (overall_p + overall_r) > 0 else 0.0

    return {
        "per_class": per_class,
        "overall_p": overall_p,
        "overall_r": overall_r,
        "overall_f1": overall_f1,
        "damaged_images": len(damaged_images),
        "damaged_detected": damaged_detected,
        "image_level_recall": img_recall,
        "undamaged_images": len(undamaged_images),
        "false_alarm_images": false_alarm_images,
        "false_alarm_rate": false_alarm_rate
    }


def compare_with_reference_csv(app_csv: str, ref_csv: str, conf_thr=0.35, iou_thr=0.5):
    """
    Compares on-device detections against desktop PyTorch reference detections.
    """
    df_app = pd.read_csv(app_csv)
    df_ref = pd.read_csv(ref_csv)

    df_app = df_app[df_app["confidence"] >= conf_thr]
    df_ref = df_ref[df_ref["confidence"] >= conf_thr]

    images = sorted(list(set(df_app["image_id"].unique()) | set(df_ref["image_id"].unique())))
    print(f"\n========================================================")
    print(f"DETECTION PARITY COMPARISON (Conf >= {conf_thr:.2f}, IoU >= {iou_thr:.2f})")
    print(f"App detections: {len(df_app)} | Ref detections: {len(df_ref)} | Images: {len(images)}")
    print(f"========================================================\n")

    agreed_images = 0
    total_app_boxes = len(df_app)
    matched_app_boxes = 0

    for img in images:
        a_dets = df_app[df_app["image_id"] == img]
        r_dets = df_ref[df_ref["image_id"] == img]

        img_agreed = True
        matched_ref = set()

        for _, ad in a_dets.iterrows():
            abox = [ad["x1"], ad["y1"], ad["x2"], ad["y2"]]
            acls = ad["class_id"]
            best_iou = 0.0
            best_ridx = -1
            for ridx, rd in r_dets.iterrows():
                if rd["class_id"] != acls or ridx in matched_ref:
                    continue
                iou = compute_iou(abox, [rd["x1"], rd["y1"], rd["x2"], rd["y2"]])
                if iou > best_iou:
                    best_iou = iou
                    best_ridx = ridx

            if best_iou >= iou_thr:
                matched_app_boxes += 1
                matched_ref.add(best_ridx)
            else:
                img_agreed = False

        if len(r_dets) != len(a_dets) or not img_agreed:
            img_agreed = False
        else:
            agreed_images += 1

    img_agreement_rate = (agreed_images / len(images) * 100) if images else 0.0
    box_agreement_rate = (matched_app_boxes / total_app_boxes * 100) if total_app_boxes > 0 else 0.0

    print(f"Per-Image Perfect Agreement: {agreed_images}/{len(images)} ({img_agreement_rate:.1f}%)")
    print(f"Box-Level Agreement (IoU >= {iou_thr}): {matched_app_boxes}/{total_app_boxes} ({box_agreement_rate:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Evaluate CarDD predictions")
    parser.add_argument("--detections", required=True, help="Path to detections.csv")
    parser.add_argument("--labels", default=None, help="Directory containing YOLO format .txt label files")
    parser.add_argument("--reference", default=None, help="Path to reference predictions CSV from PyTorch best.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold for evaluation (default: 0.35)")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold for evaluation (default: 0.50)")

    args = parser.parse_args()

    if args.reference:
        compare_with_reference_csv(args.detections, args.reference, conf_thr=args.conf, iou_thr=args.iou)
        return

    if not args.labels:
        print("Error: Either --labels or --reference must be specified.")
        sys.exit(1)

    df = pd.read_csv(args.detections)
    gt = load_ground_truth(args.labels, df)

    print(f"\n========================================================")
    print(f"OFFLINE ACCURACY EVALUATION (Conf >= {args.conf:.2f}, IoU >= {args.iou:.2f})")
    print(f"Detections CSV: {args.detections} ({len(df)} total rows)")
    print(f"Ground truth label images: {len(gt)}")
    print(f"========================================================\n")

    ap_res = evaluate_ap50(df, gt, iou_threshold=args.iou)
    mAP50 = np.mean([v["ap50"] for v in ap_res.values()]) if ap_res else 0.0

    thr_res = evaluate_at_threshold(df, gt, conf_thr=args.conf, iou_thr=args.iou)

    header = f"{'Class':<16} | {'GT':<6} | {'TP':<6} | {'FP':<6} | {'Precision':<10} | {'Recall':<10} | {'F1':<10} | {'AP50':<8}"
    print(header)
    print("-" * len(header))

    for cls, val in thr_res["per_class"].items():
        ap = ap_res.get(cls, {}).get("ap50", 0.0)
        print(f"{val['name']:<16} | {val['gt']:<6} | {val['tp']:<6} | {val['fp']:<6} | "
              f"{val['precision']:<10.3f} | {val['recall']:<10.3f} | {val['f1']:<10.3f} | {ap:<8.3f}")

    print("-" * len(header))
    print(f"{'OVERALL (mAP50)':<16} | {'-':<6} | {'-':<6} | {'-':<6} | "
          f"{thr_res['overall_p']:<10.3f} | {thr_res['overall_r']:<10.3f} | {thr_res['overall_f1']:<10.3f} | {mAP50:<8.3f}\n")

    print(f"--- IMAGE-LEVEL METRICS ---")
    print(f"Damaged cars detection rate: {thr_res['damaged_detected']}/{thr_res['damaged_images']} ({thr_res['image_level_recall']*100:.1f}%)")
    print(f"False-alarm rate on undamaged: {thr_res['false_alarm_images']}/{thr_res['undamaged_images']} ({thr_res['false_alarm_rate']*100:.1f}%)\n")


if __name__ == "__main__":
    main()
