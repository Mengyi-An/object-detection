"""
Draw the figures for the README.

1. figures/experiments.png: AP / AP50 / AP75 of the three experiments in data/metrics.json
   (written by src/evaluate.py)
2. figures/category_ap.png: the 10 best and 10 worst categories (prompt "a photo of a ...")
3. figures/default_examples.png: default mode, the 80 COCO names as queries
4. figures/custom_examples.png: custom mode, free text queries

The examples use the same settings as the web demo: score >= 0.2, then nms().

Usage:
    python -m src.plot
"""

import os
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from src.data import images_file, load_annotations
from src.model import load_model, detect
from src.boxes import nms
from src.detect import make_queries, prompts
from src.evaluate import metrics_path
from src.export_demo import browser_threshold

figures_path = os.path.join(os.path.dirname(__file__), "..", "figures")

# COCO val2017 image ids
default_examples = [397133, 88462, 359937]
custom_examples = [
    (231088, ["red umbrella", "blue umbrella"]),
    (512836, ["red umbrella", "dog", "boots"]),
    (561256, ["woman wearing a hat", "camera", "ceiling lamp"]),
]

experiment_colors = {"photo": "#2a78d6", "plain": "#86b6ef", "photo_nms": "#1f9d55"}
experiment_names = {
    "photo": '"a photo of a person"',
    "plain": '"person"',
    "photo_nms": '"a photo of a person" + nms',
}
box_colors = ["#2f6fde", "#d6452f", "#1f9d55", "#c27c0e", "#8e44ad", "#0f8a9d", "#c2185b", "#5d6d1e"]
text_color = "#52514e"


def load_metrics():
    with open(metrics_path) as f:
        return json.load(f)


def quiet_axes(ax):
    """
    function: no top/right frame, light grid behind the bars
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def plot_experiments(metrics):
    stats = ["AP", "AP50", "AP75"]
    names = list(metrics)
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for n in range(len(names)):
        name = names[n]
        values = []
        positions = []
        for s in range(len(stats)):
            values.append(metrics[name][stats[s]])
            positions.append(s - 0.4 + width * (n + 0.5))
        bars = ax.bar(positions, values, width=width * 0.95, color=experiment_colors[name], label=experiment_names[name])

        # write the value above each bar
        for bar, value in zip(bars, values):
            x = bar.get_x() + bar.get_width() / 2
            ax.text(x, value + 0.01, f"{value:.3f}", ha="center", fontsize=7, color=text_color)

    ax.set_xticks(range(len(stats)))
    ax.set_xticklabels(stats)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("COCO AP", color=text_color)
    ax.set_title(f"OWL-ViT B/32 on COCO val2017 (5000 images, no training)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.yaxis.grid(True, color="#e5e5e5")
    quiet_axes(ax)

    out_path = os.path.join(figures_path, "experiments.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"saved to {out_path}")


def plot_category_ap(metrics):
    category_ap = metrics["photo"]["per_category_AP"]
    ranked = sorted(category_ap.items(), key=lambda item: item[1])
    worst = ranked[:10]
    best = ranked[-10:]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, part, color, title in [(axes[0], best, "#2a78d6", "10 best categories"),
                                   (axes[1], worst, "#d6452f", "10 worst categories")]:
        names = []
        values = []
        for name, value in part:
            names.append(name)
            values.append(value)
        ax.barh(names, values, color=color)
        for i in range(len(values)):
            ax.text(values[i] + 0.01, i, f"{values[i]:.2f}", va="center", fontsize=8, color=text_color)
        ax.set_xlim(0, 0.8)
        ax.set_title(title)
        ax.xaxis.grid(True, color="#e5e5e5")
        quiet_axes(ax)

    fig.suptitle("AP per category (IoU 0.50:0.95)")
    fig.tight_layout()
    out_path = os.path.join(figures_path, "category_ap.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"saved to {out_path}")


def draw_detections(ax, image, boxes, scores, labels, title):
    """
    function: show the image with one colored box and tag per detection
    """
    ax.imshow(image)
    colors = {}
    for box, score, label in zip(boxes, scores, labels):
        if label not in colors:
            colors[label] = box_colors[len(colors) % len(box_colors)]
        color = colors[label]
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2))
        ax.text(x1, y1, f"{label} {score:.2f}", fontsize=7, color="white", va="bottom",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1})
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def run_example(model, processor, image_id, names):
    """
    function: detect the given names in one COCO image, like the web demo does

    output: the image, and boxes / scores / names of the kept detections
    """
    path = os.path.join(images_file, f"{image_id:012d}.jpg")
    image = Image.open(path).convert("RGB")

    queries = []
    query_to_name = {}
    for name in names:
        query = prompts["photo"].format(name)
        queries.append(query)
        query_to_name[query] = name

    boxes, scores, box_labels = detect(model, processor, queries, image, browser_threshold)
    kept = nms(boxes, scores, box_labels)

    kept_boxes = []
    kept_scores = []
    kept_names = []
    for i in kept:
        kept_boxes.append(boxes[i])
        kept_scores.append(scores[i])
        kept_names.append(query_to_name[box_labels[i]])
    return image, kept_boxes, kept_scores, kept_names


def plot_examples(model, processor, examples, file_name, suptitle):
    fig, axes = plt.subplots(1, len(examples), figsize=(5 * len(examples), 4.2))
    for ax, (image_id, names, title) in zip(axes, examples):
        image, boxes, scores, kept_names = run_example(model, processor, image_id, names)
        draw_detections(ax, image, boxes, scores, kept_names, title)

    fig.suptitle(suptitle)
    fig.tight_layout()
    out_path = os.path.join(figures_path, file_name)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved to {out_path}")


if __name__ == "__main__":
    os.makedirs(figures_path, exist_ok=True)

    metrics = load_metrics()
    plot_experiments(metrics)
    plot_category_ap(metrics)

    images, id_to_name = load_annotations()
    coco_names = list(id_to_name.values())
    model, processor = load_model()

    examples = []
    for image_id in default_examples:
        examples.append((image_id, coco_names, "queries: the 80 COCO names"))
    plot_examples(model, processor, examples, "default_examples.png",
                  f"Default mode: 80 COCO categories, score >= {browser_threshold}")

    examples = []
    for image_id, names in custom_examples:
        examples.append((image_id, names, "queries: " + ", ".join(names)))
    plot_examples(model, processor, examples, "custom_examples.png",
                  f"Custom mode: any text, score >= {browser_threshold}")
