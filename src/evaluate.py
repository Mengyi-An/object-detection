"""
Evaluate the detections of src/detect.py with the standard COCO metric (mAP), using pycocotools.

How a detection is judged:
    IoU = overlap area / union area of a detected box and a ground-truth box of the same category.
    A detection is correct if its IoU with a not-yet-matched ground-truth box is >= a threshold.
    Going down the list of detections sorted by score gives a precision-recall curve,
    AP is the area under it. COCO averages AP over the 80 categories and over
    10 IoU thresholds 0.50, 0.55, ..., 0.95 (strict: boxes must be tight).
    AP50 uses only IoU 0.50 (loose), AP75 only 0.75.
    iscrowd boxes are ignored: detections on them count neither as right nor wrong.

Experiments (one column each):
    photo:      queries "a photo of a person", ...
    plain:      queries "person", ...
    photo_nms:  photo, then duplicate boxes removed with nms() (what the web demo shows)

Output: data/metrics.json (the numbers of each experiment, plus the AP of every category)

Usage:
    python -m src.evaluate
    python -m src.evaluate --limit 50     # only the first 50 images (after src.detect --limit 50)
"""

import os
import io
import json
import argparse
import contextlib
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from src.data import data_path, instances_file
from src.model import model_name
from src.boxes import nms
from src.detect import prompts, detections_path

metrics_path = os.path.join(data_path, "metrics.json")
nms_iou = 0.5

# names of the 12 numbers in COCOeval.stats, we keep the first 6 and AR@100
stat_names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
kept_stats = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100"]


def quietly(function, *args):
    """
    function: call a pycocotools function without its progress messages
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def load_detections(prompt, limit):
    path = detections_path(prompt)
    if limit is not None:
        path = path.replace(".json", f"_first{limit}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def remove_duplicates(detections):
    """
    function: run nms() on the detections of each image
    the detections are in the COCO format ([x, y, w, h]), nms() needs [x1, y1, x2, y2]
    """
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
            boxes.append([x, y, x + w, y + h])
            scores.append(detection["score"])
            labels.append(detection["category_id"])

        for i in nms(boxes, scores, labels, nms_iou):
            kept_detections.append(image_detections[i])
    return kept_detections


def per_category_ap(coco_eval, coco_gt):
    """
    function: AP of every category (averaged over the 10 IoU thresholds)

    coco_eval.eval["precision"] has shape (10 IoU, 101 recall points, 80 categories, 4 areas, 3 maxDets)
    area index 0 = all sizes, maxDets index 2 = 100 boxes per image
    -1 means "no ground truth for this category"
    """
    precision = coco_eval.eval["precision"]
    category_ids = coco_eval.params.catIds

    result = {}
    for k in range(len(category_ids)):
        values = precision[:, :, k, 0, 2]
        values = values[values > -1]
        if len(values) == 0:
            continue
        name = coco_gt.cats[category_ids[k]]["name"]   # cats: {1: {"id": 1, "name": "person", ...}, ...}
        result[name] = float(np.mean(values))
    return result


def evaluate(coco_gt, detections, image_ids):
    """
    function: score one list of detections

    output: dict of the kept stats, and the AP of every category
    """
    # loadRes adds fields to the dicts, so give it copies
    copies = []
    for detection in detections:
        copies.append(dict(detection))

    coco_dt = quietly(coco_gt.loadRes, copies)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids

    quietly(coco_eval.evaluate)
    quietly(coco_eval.accumulate)
    coco_eval.summarize()     # prints the standard 12-line COCO table

    stats = {}
    for i in range(len(stat_names)):
        name = stat_names[i]
        if name in kept_stats:
            stats[name] = float(coco_eval.stats[i])
    return stats, per_category_ap(coco_eval, coco_gt)


if __name__ == "__main__":
