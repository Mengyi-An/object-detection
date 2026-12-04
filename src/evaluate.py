"""
Score the detections of src/detect.py with the standard COCO metric (mAP), using pycocotools.

A detected box is correct if it overlaps a ground-truth box of the same category enough (IoU).
AP: averaged over the 80 categories and over IoU thresholds 0.50, 0.55, ..., 0.95.
AP50 / AP75: only IoU 0.50 (loose) / 0.75 (strict).

Experiments:
    photo:      queries "a photo of a person", ...
    plain:      queries "person", ...
    photo_nms:  photo, then duplicate boxes removed with nms() (what the web demo shows)

Output: data/metrics.json

Usage:
    python -m src.evaluate
"""

import os
import json
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from src.data import data_path, instances_file
from src.boxes import nms
from src.detect import detections_path

metrics_path = os.path.join(data_path, "metrics.json")
nms_iou = 0.5


def load_detections(prompt):
    """
    function: read the boxes saved by src/detect.py
    """
    with open(detections_path(prompt)) as f:
        return json.load(f)


def remove_duplicates(detections):
    """
    function: run nms() on the boxes of each image
    """
    # group the boxes by image: {image_id: [box, box, ...]}
    by_image = {}
    for detection in detections:
        image_id = detection["image_id"]
        if image_id not in by_image:
            by_image[image_id] = []
        by_image[image_id].append(detection)

    kept_detections = []
    for image_detections in by_image.values():
        boxes = []
        scores = []
        labels = []
        for detection in image_detections:
            x, y, w, h = detection["bbox"]
            boxes.append([x, y, x + w, y + h])      # nms() needs [x1, y1, x2, y2]
            scores.append(detection["score"])
            labels.append(detection["category_id"])

        for i in nms(boxes, scores, labels, nms_iou):
            # nms_iou give us the indices of the boxes to keep
            kept_detections.append(image_detections[i])
    return kept_detections


def per_category_ap(coco_eval, coco_gt):
    """
    function: AP of every category, e.g. {"person": 0.45, "car": 0.31, ...}
    """
    # precision of every (IoU threshold, recall point, category, object size, max boxes)
    precision = coco_eval.eval["precision"]
    category_ids = coco_eval.params.catIds

    print(type(precision), precision.shape)
    print(type(category_ids))

    result = {}
    for k in range(len(category_ids)):
        # category k, all object sizes (0), up to 100 boxes per image (2)
        values = precision[:, :, k, 0, 2]
        values = values[values > -1]                    # -1 = no value
        name = coco_gt.cats[category_ids[k]]["name"]
        result[name] = float(np.mean(values))
    return result


def evaluate(coco_gt, detections):
    """
    function: compare the detections with the ground truth, return the metrics
    """
    coco_dt = coco_gt.loadRes(detections)               # load predicted results and convert format to pycocotools
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")      # compare boxes with ground truth
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()                               # prints the COCO table

    stats = {
        "AP": coco_eval.stats[0],
        "AP50": coco_eval.stats[1],
        "AP75": coco_eval.stats[2],
        "AP_small": coco_eval.stats[3],
        "AP_medium": coco_eval.stats[4],
        "AP_large": coco_eval.stats[5],
        "AR100": coco_eval.stats[8],
        "per_category_AP": per_category_ap(coco_eval, coco_gt),
    }
    return stats


if __name__ == "__main__":
    coco_gt = COCO(instances_file)      # ground truth

    photo = load_detections("photo")
    plain = load_detections("plain")
    photo_nms = remove_duplicates(photo)

    metrics = {
        "photo": evaluate(coco_gt, photo),
        "plain": evaluate(coco_gt, plain),
        "photo_nms": evaluate(coco_gt, photo_nms),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"saved to {metrics_path}")
