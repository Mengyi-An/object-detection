# Open-Vocabulary Object Detection

Open-vocabulary object detection with OWL-ViT: type any object name to find it in a photo, evaluated with COCO mAP and running in the browser.

**Live demo: https://mengyi-an.github.io/image-classifier/#detect**

Upload a photo and leave the text empty to box the 80 everyday objects of COCO, or type your own words such as *red umbrella, woman wearing a hat*. The demo is a tab of my [image classifier](https://github.com/Mengyi-An/image-classifier) page, next to the [CLIP image search](https://github.com/Mengyi-An/image-search) tab.

## How It Works

OWL-ViT is CLIP with two small heads added on top. No training is done here, the pretrained `google/owlvit-base-patch32` is used as it is.

```
image -> ViT (from CLIP) -> 24 x 24 = 576 patch vectors, each patch predicts
             box head   -> one box
             class head -> a similarity score with every text query
texts -> text encoder (from CLIP) -> one vector per query
```

Every box takes the query with the highest score as its label, boxes below a score threshold are dropped, and duplicate boxes of the same object are removed with non-maximum suppression. Because the label comes from comparing with text, the same model can look for the 80 COCO names (default mode) or for any words a user types (custom mode).

## Results

All 5,000 COCO val2017 images, the 80 category names as queries, standard COCO metrics (pycocotools):

| Queries                              | AP              | AP50            | AP75            |
| ------------------------------------ | --------------- | --------------- | --------------- |
| `"person"`                         | 23.7            | 38.5            | 24.9            |
| **`"a photo of a person"`**  | **28.6**  | 45.3            | **30.1**  |
| `"a photo of a person"` + NMS      | 28.5            | **46.3**  | 29.4            |

<img src="figures/experiments.png" alt="COCO AP of the three experiments" width="520">

- Nothing was fine-tuned on COCO: the category names are only given as text at test time, and the model still finds most large objects. (OWL-ViT was trained on Objects365 and Visual Genome, whose images partly overlap with COCO, so this is not a strictly unseen test.)
- The prompt matters: wrapping the name in "a photo of a ..." (the sentence style CLIP was trained on) raises AP by 4.9 points.
- Removing duplicate boxes (NMS) makes the picture cleaner but hardly changes AP: it helps at the loose IoU 0.5 and hurts slightly at strict IoUs. The demo uses it because people look at the boxes.
- Small objects are hard (AP 11.0 small vs 48.0 large). An image is resized to 768×768 and cut into 32×32 patches, so a small object covers only part of one patch.

<img src="figures/category_ap.png" alt="AP per category" width="700">

Animals and vehicles work best. The worst category, **mouse** (AP 0.01), shows a weakness of open vocabularies: COCO means a computer mouse, but "a photo of a mouse" makes CLIP think of the animal. Small kitchen items (knife, spoon) and accessories (handbag, backpack) are the other weak spots.

<img src="figures/default_examples.png" alt="Default mode examples" width="760">

<img src="figures/custom_examples.png" alt="Custom mode examples" width="760">

Custom queries work for objects outside COCO (boots, ceiling lamp, camera), but attributes are less reliable: a white umbrella is labeled "red umbrella".

### Browser model

The demo runs the same model converted to ONNX ([onnx-community/owlvit-base-patch32-ONNX](https://huggingface.co/onnx-community/owlvit-base-patch32-ONNX)) with Transformers.js. The full-precision file is 612 MB, too large for a web page, so the demo uses the 8-bit quantized one. Measured on the first 50 images with the same evaluation (on the [Xenova](https://huggingface.co/Xenova/owlvit-base-patch32) export, whose 8-bit file does not load in current Transformers.js; the onnx-community 8-bit file scores the same within 0.2 AP):

| Model                     | Size   | AP (first 50 images) |
| ------------------------- | ------ | -------------------- |
| PyTorch, full precision   | 612 MB | 35.8                 |
| ONNX fp16                 | 307 MB | 35.8                 |
| ONNX 4-bit                | 192 MB | 33.2                 |
| **ONNX 8-bit (demo)**   | 155 MB | 30.5                 |

The 8-bit model is the smallest and fastest, at the cost of some accuracy, so the demo finds a bit less than the numbers above.

## Project Structure

```
src/
  data.py          download COCO and read the box annotations
  model.py         load OWL-ViT, detect objects named by text in one image
  boxes.py         IoU and non-maximum suppression (removes duplicate boxes)
  detect.py        run the 80 COCO names on all 5,000 images
  evaluate.py      COCO mAP of the three experiments
  plot.py          result plots
  export_demo.py   export settings for the browser demo
figures/           result plots
```

## Usage

```bash
pip install -r requirements.txt

python -m src.data                    # download COCO val2017 (~1 GB)
python -m src.detect                  # "a photo of a ..." queries -> data/detections_photo.json
python -m src.detect --prompt plain   # category names only    -> data/detections_plain.json
python -m src.evaluate                # data/metrics.json
python -m src.plot                    # figures
python -m src.export_demo             # -> ../image-classifier/docs/detect/
```

`python -m src.model` runs a quick test on one image. On an Apple M-series GPU (`mps`) detection takes about 0.3 s per image. Without a GPU it is several times slower; [Google Colab](https://colab.research.google.com/) with a free T4 works too.
