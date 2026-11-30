"""
Remove duplicate boxes of the same object. Boxes are [x1, y1, x2, y2] in pixels.

    iou()  how much two boxes overlap, between 0 and 1
    nms()  keep the highest-score box, drop boxes of the same label that overlap it too much

Usage:
    python -m src.boxes
"""


def iou(box_a, box_b):      # iou: Intersection over Union
    """
    function: Intersection over Union of two [x1, y1, x2, y2] boxes, between 0 and 1
    """
    # the overlapping rectangle
    # box = [x1, y1, x2, y2]
    # box[0] = x1  left edge
    # box[1] = y1  top edge
    # box[2] = x2  right edge
    # box[3] = y2  bottom edge
    width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = width * height

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    # union = both areas - minus the overlap
    union = area_a + area_b - intersection
    return intersection / union


def nms(boxes, scores, labels, iou_threshold=0.5):      # nms: Non-Maximum Suppression
    """
    function: removes duplicate boxes of the same object

    input: three lists of the same length, one item per box
        boxes: [[x1, y1, x2, y2], ...]
        scores: [0.43, ...]
        labels: ["a photo of a bowl", ...]   boxes with different labels never remove each other

    output: indices of the kept boxes, best first
    """
    # box indices sorted by score, highest first: [3, 0, 7, ...]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    kept = []
    for i in order:
        duplicate = False
        for j in kept:
            # j has a higher score than i, so if they are the same object, i is the duplicate
            if labels[i] == labels[j] and iou(boxes[i], boxes[j]) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(i)
    return kept


if __name__ == "__main__":
    # two boxes of the same bowl (from the first COCO image) and one box far away
    boxes = [[57, 290, 136, 328], [62, 290, 130, 318], [384, 71, 501, 348]]
    scores = [0.31, 0.10, 0.43]
    labels = ["bowl", "bowl", "person"]

    print(f"IoU of the two bowl boxes: {iou(boxes[0], boxes[1]):.2f}")
    print(f"IoU of a bowl and the person: {iou(boxes[0], boxes[2]):.2f}")

    kept = nms(boxes, scores, labels)
    print(f"kept boxes: {kept}")    # [2, 0]: the person and the better bowl box
