"""
Export the settings the browser demo needs (the "Object detection" tab of image-classifier).

The tab runs OWL-ViT itself with Transformers.js, so no images or vectors are exported, only:
    detect/meta.json   browser model name, prompt template, the 80 COCO category names
                       (the default queries), the default score threshold, the nms IoU,
                       and the COCO mAP from data/metrics.json (shown on the page)

In the browser, "onnx-community/owlvit-base-patch32-ONNX" is the same model converted to ONNX and quantized
to 8 bits (156 MB instead of 612 MB). detect.js follows the post-processing of src/model.py:
best text per box, score threshold, then nms() to remove duplicate boxes.

Output: ../image-classifier/docs/detect/ (the image-classifier repo next to this one)

Usage:
    python -m src.export_demo
"""

import os
import json
from src.data import load_annotations
from src.detect import prompts
from src.evaluate import metrics_path, nms_iou

demo_path = os.path.join(os.path.dirname(__file__), "..", "..", "image-classifier", "docs", "detect")
browser_model_name = "onnx-community/owlvit-base-patch32-ONNX"
browser_threshold = 0.2     # people look at these boxes, so much higher than the 0.01 used for mAP


def load_coco_ap():
    """
    function: mAP of the setting the browser uses ("a photo of a ..." + nms), None if not evaluated yet
    """
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path) as f:
        metrics = json.load(f)
    return round(metrics["photo_nms"]["AP"], 4)


if __name__ == "__main__":
    images, id_to_name = load_annotations()
    categories = list(id_to_name.values())

    meta = {
        "model": browser_model_name,
        "prompt": prompts["photo"],
        "categories": categories,
        "threshold": browser_threshold,
        "nms_iou": nms_iou,
        "coco_ap": load_coco_ap(),
    }

    os.makedirs(demo_path, exist_ok=True)
    meta_path = os.path.join(demo_path, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"{len(categories)} categories, prompt '{meta['prompt']}', COCO mAP {meta['coco_ap']}")
    print(f"saved to {meta_path}")
