"""
Load the pretrained OWL-ViT model and detect objects described by text in an image.

OWL-ViT = CLIP + two small heads, so it can find any object named in text:
    image -> ViT (from CLIP) -> 24 x 24 = 576 patch vectors, each patch predicts:
        box head   -> one box                          pred_boxes (1, 576, 4)
        class head -> similarity with every text query  logits     (1, 576, N)
    texts -> text encoder (from CLIP) -> N text vectors
Post-processing keeps, for every box, the text with the highest score,
drops boxes below the threshold and converts boxes to pixels of the original image.

Usage:
    python -m src.model
"""

import torch
from PIL import Image
from transformers import  OwlViTForObjectDetection, OwlViTProcessor

model_name = "google/owlvit-base-patch32"
threshold = 0.1

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def load_model():
    """
    function: load OWL-ViT and its processor
    """
    # load model
    model = OwlViTForObjectDetection.from_pretrained(model_name)
    model = model.to(device)
    model.eval()

    # load processor, 推理前：把图片和文本转换成模型需要的张量；推理后：把模型原始输出转换成可读的检测结果。
    processor = OwlViTProcessor.from_pretrained(model_name)

    return model, processor


def detect(model, processor, labels, image, threshold=threshold):
    """
    function: find the objects described by texts in one image

    input:
        labels: list of N text queries, e.g. ["a photo of a person", "a photo of a dog"]
        image: one PIL image (RGB)
        threshold: boxes with a lower score are dropped

    output: three lists of the same length, one item per detected box
        boxes: [[x1, y1, x2, y2], ...]   top-left and bottom-right corners, in pixels
               (COCO annotations use [x, y, w, h] instead)
        scores: [0.35, ...]              between 0 and 1
        text_labels: ["a photo of a person", ...]
    """
    # images = [img1, img2], text = [["cat", "dog"], ["car", "person"]]
    # inputs included: "input_ids", "attention_mask", "pixel_values"
    inputs = processor(text = [labels], images=image, padding=True, return_tensors="pt")
    inputs = inputs.to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # logits → [0, 1], target_size：还原原图尺寸， text_labels：还原文本标签
    results = processor.post_process_grounded_object_detection(outputs, threshold, target_sizes=[(image.height, image.width)], text_labels=[labels])
    result = results[0]
    
    boxes = result["boxes"]
    scores = result["scores"]
    text_labels = result["text_labels"]

    boxes = boxes.cpu().tolist()
    scores = scores.cpu().tolist()

    return boxes, scores, text_labels


def iou(box_a, box_b):
    """
    function: overlap of two [x1, y1, x2, y2] boxes = intersection area / union area, between 0 and 1
    """
    width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = width * height
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)


def nms(boxes, scores, labels, iou_threshold=0.5):
    """
    function: non-maximum suppression, removes duplicate boxes of the same object
    OWL-ViT sometimes gives one object two boxes from neighbouring patches (see the bowls in the test below).
    Go through the boxes from the highest score down, keep a box unless it overlaps
    an already kept box with the same label by more than iou_threshold.
    The web demo (detect.js) does the same.

    output: indices of the kept boxes, best first
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept = []
    for i in order:
        duplicate = False
        for j in kept:
            if labels[i] == labels[j] and iou(boxes[i], boxes[j]) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(i)
    return kept


if __name__ == "__main__":
    from src.data import load_annotations

    # test on the first COCO image: it has persons and bowls, but no dog
    images, id_to_name = load_annotations()
    first_image = images[0]
    image = Image.open(first_image["path"]).convert("RGB")

    model, processor = load_model()
    labels = ["a photo of a person", "a photo of a bowl", "a photo of a dog"]
    boxes, scores, text_labels = detect(model, processor, labels, image)

    print(f"device: {device}")
    print(f"image: {first_image['path']}, size {image.width} x {image.height}")
    print(f"{len(boxes)} boxes with score >= {threshold}:")
    for box, score, label in zip(boxes, scores, text_labels):
        x1, y1, x2, y2 = box
        print(f"  {label:22s} {score:.2f}  [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

    kept = nms(boxes, scores, text_labels)
    print(f"after removing duplicates (nms): {len(kept)} boxes")

    # ground truth of the same image, converted to [x1, y1, x2, y2]
    print("ground truth (person, bowl):")
    for box in first_image["boxes"]:
        if box["category"] in ["person", "bowl"]:
            x, y, w, h = box["bbox"]
            print(f"  {box['category']:22s}       [{x:.0f}, {y:.0f}, {x + w:.0f}, {y + h:.0f}]")
