"""
Run OWL-ViT on every COCO val2017 image with the 80 category names as text queries.

    5000 images x 80 queries -> boxes -> data/detections_<prompt>.json

Usage:
    python -m src.detect                   # "a photo of a ..." , all 5000 images
    python -m src.detect --prompt plain    # category names only
    python -m src.detect --limit 50        # only the first 50 images, to measure the speed
"""

import os
import json
import time
import argparse
from PIL import Image
from src.data import data_path, load_annotations
from src.model import load_model, detect, device

prompts = {
    "photo": "a photo of a {}",
    "plain": "{}",
}
threshold = 0.01
max_detections = 100    # COCO evaluation looks at the 100 best boxes per image


def detections_path(prompt):
    return os.path.join(data_path, f"detections_{prompt}.json")


def make_queries(id_to_name, prompt):
    """
    function: turn the 80 category names into text queries,
              and map each query back to its COCO category id

    output:
        texts: ["a photo of a person", "a photo of a bicycle", ...]   80 queries for detect()
        text_to_id: {"a photo of a person": 1, ...}                   query -> COCO category id
    """
    template = prompts[prompt]      # "a photo of a {}" or "{}"
    texts = []
    text_to_id = {}
    for category_id, category_name in id_to_name.items():
        text = template.format(category_name)
        texts.append(text)
        text_to_id[text] = category_id
    return texts, text_to_id



def convert_to_coco(image_id, boxes, scores, box_labels, text_to_id):
    """
    function: convert the boxes of one image to the COCO format
    As detect() gives [x1, y1, x2, y2] (two corners), COCO wants [x, y, w, h] (corner + size)
    
    Be careful: we keep only the max_detections boxes with the highest scores
    """
    results = []
    for box, score, box_label in zip(boxes, scores, box_labels):
        x1, y1, x2, y2 = box
        result = {
            "image_id": image_id,
            "category_id": text_to_id[box_label],
            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
            "score": round(score, 4),
        }
        results.append(result)

    # sort by score, best first, and keep the top max_detections
    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:max_detections]


def run_detection(model, processor, images, texts, text_to_id):
    """
    function: detect objects in every image

    output: list of all boxes of all images, in the COCO format
    """
    detections = []
    n_images = len(images)
    start_time = time.time()

    for index in range(n_images):
        image_info = images[index]

        # convert("RGB"): a few COCO images are grayscale, the model needs 3 channels
        image = Image.open(image_info["image_path"]).convert("RGB")
        boxes, scores, box_labels = detect(model, processor, texts, image, threshold)
        detections += convert_to_coco(image_info["id"], boxes, scores, box_labels, text_to_id)

        # progress message
        if (index + 1) % 500 == 0:
            seconds = time.time() - start_time
            print(f"  {index + 1} / {n_images} images, {seconds:.0f}s", flush=True)

    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", choices=list(prompts), default="photo")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N images")
    args = parser.parse_args()

    images, id_to_name = load_annotations()
    if args.limit is not None:
        images = images[:args.limit]
    texts, text_to_id = make_queries(id_to_name, args.prompt)
    model, processor = load_model()

    print(f"Detecting {len(texts)} categories in {len(images)} images on {device}, prompt '{prompts[args.prompt]}' ...")
    start_time = time.time()
    detections = run_detection(model, processor, images, texts, text_to_id)
    seconds = time.time() - start_time

    out_path = detections_path(args.prompt)
    if args.limit is not None:
        out_path = out_path.replace(".json", f"_first{args.limit}.json")
    with open(out_path, "w") as f:
        json.dump(detections, f)

    print(f"{len(detections)} boxes, took {seconds:.0f}s ({seconds / len(images):.2f}s per image)")
    print(f"saved to {out_path}")
