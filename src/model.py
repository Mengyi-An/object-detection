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
    # load model
    model = OwlViTForObjectDetection.from_pretrained(model_name)
    model = model.to(device)
    model.eval()

    # load processor, 推理前：把图片和文本转换成模型需要的张量；推理后：把模型原始输出转换成可读的检测结果。
    processor = OwlViTProcessor.from_pretrained(model_name)

    return model, processor


def detect(model, processor, labels, image, threshold=threshold):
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

if __name__ == "__main__":
    model = load_model()
