# SmartVision AI — viva preparation

SmartVision AI classifies a single object into one of 25 COCO classes with four ImageNet CNNs, and detects those same 25 classes in a full scene with a fine-tuned YOLOv8m model, served through a Streamlit app.

Developed by [Sumathi S](https://www.linkedin.com/in/sumathisaravanan). GitHub: [sumathis15/SmartVision_AI](https://github.com/sumathis15/SmartVision_AI).

---

## Table of contents

- [Project in one minute](#3-project-in-one-minute)
- [System architecture](#4-system-architecture)
- [The data](#5-the-data)
- [The model](#6-the-model-or-core-algorithm)
- [Preprocessing](#7-preprocessing)
- [Training or build procedure](#8-training-or-build-procedure)
- [How a result is produced at runtime](#9-how-the-main-output-is-produced-at-runtime)
- [Evaluation](#10-evaluation)
- [Limitations and honest caveats](#11-limitations-and-honest-caveats)
- [Viva questions and short model answers](#12-viva-questions-and-short-model-answers)
- [Setup and how to run](#13-setup-and-how-to-run)
- [Repository layout](#14-repository-layout)
- [Glossary](#15-glossary)
- [Demo guide](#16-demo-guide)
- [Shorter viva flow script](#17-shorter-viva-flow-script)
- [Detailed explanation script](#18-detailed-explanation-script)
- [Deep learning and computer vision concepts](#19-deep-learning-and-computer-vision-concepts)

---

## 3. Project in one minute

| Piece | What it is in this repo |
|---|---|
| **Task** | 25-class image classification (one crop → one label) and 25-class object detection (one scene → many boxes). The class list does **not** include `train`. |
| **Data** | A subset of COCO 2017 streamed from Hugging Face `detection-datasets/coco` (the `train` split). The notebook then makes its **own** 70 / 15 / 15 split with seed 42. Target: 200 quality crops per class. |
| **Method** | Transfer learning: VGG16, ResNet50, MobileNetV2, EfficientNetB0 (ImageNet backbones). Detection: YOLOv8m, COCO-pretrained, `freeze=10`. |
| **Main result** (from `reports/metrics.json`) | Best CNN: **EfficientNetB0, 80.7% test accuracy** on **750** quality-crop test images. YOLO: **val mAP@0.5 = 0.763**, **test mAP@0.5 = 0.758**. |
| **UI** | Streamlit: Home, Image Classification, Object Detection, Model Performance, About. Hosted demo runs EfficientNetB0 as TFLite and YOLO as ONNX. Locally, all four Keras CNNs plus Ultralytics YOLO can run. |

**Viva answer:** “It is a 25-class COCO subset system: four transfer-learning CNNs for classification, YOLOv8m for detection, and a Streamlit app. EfficientNetB0 is the submitted classifier at 80.7% on 750 test crops. YOLO val mAP@0.5 is 76.3%.”

Do **not** say the four CNNs were all tested on the same 750 images. VGG16, ResNet50, and MobileNetV2 are recorded with `n_test = 375`. Only EfficientNetB0 has `n_test = 750`. The JSON itself says so.

---

## 4. System architecture

There are two time axes. Do not mix them.

```
SETUP (Colab, once)                          RUNTIME (laptop or Streamlit Cloud)
-------------------                          -----------------------------------
Smartvision.ipynb                            streamlit run app.py
  stream COCO  →  inspect schema             app.py  →  st.navigation
  quality crops + YOLO labels                  home.py
  70/15/15  →  smartvision_dataset/            pages/1  classification
       │                                       pages/2  detection
       ▼                                       pages/3  metrics JSON + figures
notebooks/02  four CNNs  →  *.keras            pages/4  about
notebooks/03  YOLOv8m    →  yolov8_best.pt
notebooks/04  charts, TFLite, ONNX
       │
       ▼
models/ + reports/metrics.json   (Git LFS)
       │
       └── copied into this repo; the raw dataset is NOT in git
```

**Offline / setup:** build the subset, train, write weights and `reports/metrics.json`.

**Online / runtime:** load weights, preprocess the uploaded image, run CNN and/or YOLO, draw boxes or show top-5 scores. The Performance page **reads JSON**. It does not re-evaluate the test set.

**Cloud vs local (from `requirements.txt` and `src/pipeline.py`):**

| Environment | Classifier | Detector |
|---|---|---|
| Streamlit Community Cloud (`requirements.txt`) | EfficientNetB0 via `best_cnn_dynamic.tflite` (`ai-edge-litert`) | `yolov8_best.onnx` + ONNX Runtime + Python NMS |
| Local (`requirements-local.txt`) | Four `*.keras` files + TensorFlow | `yolov8_best.pt` + Ultralytics, or ONNX fallback |

**Viva answer:** “Training is offline in Colab. The app only loads saved weights. Cloud cannot install TensorFlow or PyTorch on the free instance, so the hosted demo is TFLite plus ONNX.”

---

## 5. The data

### Source

| Fact | Where it is written |
|---|---|
| Hugging Face dataset | `detection-datasets/coco` (`src/config.py`: `HF_DATASET`) |
| Streamed split | `train` (`HF_SPLIT = "train"`) |
| Official site | [cocodataset.org](https://cocodataset.org/) |
| Our splits | 70% train, 15% val, 15% test, seed 42 (`TRAIN_RATIO` / `VAL_RATIO` / `TEST_RATIO`, `RANDOM_SEED`) |

This is **not** the official COCO val2017 / test2017 split. Images are taken from the Hugging Face **train** stream, then shuffled and split here.

**Viva answer:** “Our test set is a hold-out from the streamed COCO train split, seed 42, not the official COCO validation set.”

### The 25 classes

Exact order in `src/config.py` (this order is the softmax / YOLO class index):

person, bicycle, car, motorcycle, airplane, bus, truck, traffic light, stop sign, bench, bird, cat, dog, horse, cow, elephant, bottle, cup, bowl, pizza, cake, chair, couch, potted plant, bed.

`assert "train" not in CLASS_NAMES` is in config. The brief asked for 25 classes and excluded `train`.

### Size — what the files actually say

| Record | Number | File |
|---|---|---|
| Target images per class | 200 | `src/config.py` `IMAGES_PER_CLASS`, `Smartvision.ipynb` |
| Collection buffer | 240, then keep 200 after the quality filter | `COLLECT_BUFFER` |
| Split ratios | 70 / 15 / 15 | config + notebook |
| EfficientNet test images | **750** (30 per class) | `metrics.json` `n_test` and `eval_note` |
| VGG / ResNet / MobileNet test images | **375** (15 per class) | `metrics.json` `n_test` |
| `metrics.json` dataset header | train **1750**, val **375**, test **375** | `metrics.json` `"dataset"` |

The header 1750 / 375 / 375 is 100 images per class × 25 with a 70 / 15 / 15 split. EfficientNet’s own `eval_note` says: “Quality-crop held-out test (200 images/class, 70/15/15). Other CNNs remain on the original 375-image test split.”

If 200 per class was fully written, classification would be 5,000 images (3,500 / 750 / 750). That full folder is **not** in git, so this README cannot count files on disk.

**YOLO image counts** (unique scenes) are **not** stored in `reports/yolo_metrics.json` or the YOLO block of `metrics.json`. Do not invent a detection-set size.

### What is in git vs downloaded locally

| In git | Not in git (`.gitignore`) |
|---|---|
| `models/*.keras`, `yolov8_best.pt`, `yolov8_best.onnx`, `best_cnn_dynamic.tflite` (Git LFS) | `smartvision_dataset/` |
| `reports/metrics.json`, `reports/yolo_metrics.json`, figures, history CSVs | `yolo_runs/`, `runs/` |
| Notebooks `Smartvision.ipynb`, `02`, `03`, `04` | `notebooks/05_efficientnet_80.ipynb`, `notebooks/retrain_all_colab.ipynb`, `GUIDE.md` |

To train again you must re-run `Smartvision.ipynb` (or unzip a local `smartvision_dataset.zip` as the training notebooks expect). The app can classify and detect **without** the dataset folder, because it uses `models/`.

### Role of each split

| Split | Role |
|---|---|
| **Train** | CNN weights and YOLO fine-tune. Augmentation is applied **only** here in notebook 02. |
| **Val** | Early stopping, learning-rate reduction, ModelCheckpoint (`monitor="val_accuracy"`). YOLO’s `meets_map50_floor` flag is about **val** mAP@0.5. |
| **Test** | Final numbers in `metrics.json`. Not used to pick checkpoints in the training cells that monitor val accuracy. |

**Viva answer:** “Val is for model selection. Test is for the number I report. I must not tune on test.”

---

## 6. The model or core algorithm

Two heads of the project, same 25 names, different jobs.

### Classification — transfer learning

Each CNN is ImageNet-pretrained, `include_top=False`, input **224×224×3**. A new 25-way softmax is trained. Loss: `sparse_categorical_crossentropy`. Optimizer: Adam.

| Model | Backbone in the graph | Head (library builder in `src/models.py`) | Submitted Colab stage 2 (`notebooks/02`) |
|---|---|---|---|
| VGG16 | Frozen conv base in the builder | Flatten → Dense 256 ReLU → Dropout 0.5 → softmax | Unfreeze last **8** layers, lr `1e-5`, BN **not** frozen (`freeze_bn=False`) |
| ResNet50 | Builder unfreezes last **20** | GAP → Dense 256 → Dropout 0.4 → softmax | Then unfreeze last **40**, BN frozen |
| MobileNetV2 | Frozen base | GAP → Dense 128 → Dropout 0.3 → softmax | Unfreeze last **40**, BN frozen |
| EfficientNetB0 | Frozen base in the builder | GAP → BN → Dense 256 → BN → Dropout 0.4 → softmax | Unfreeze last **80**, lr `1e-5`, BN frozen |

Each model’s **own** `preprocess_input` is a Keras layer on the input. The app therefore sends **0–255 float RGB**. It does not apply `IMAGENET_MEAN` / `IMAGENET_STD` from config (those constants are unused at inference).

**Caveat:** `src/models.py` is the library used by the app. The **submitted EfficientNet run** is the cell in `notebooks/02_classification_training.ipynb`. That cell uses two Dropout 0.4 layers and stage-1 Adam **`1e-3`**, then last **80** layers. The helper `unfreeze_efficientnet` in `src/models.py` defaults to `n_blocks=20`. Quote the **notebook** for “how I trained EfficientNet,” not the helper’s default.

**Why not train from scratch?** 200 images per class is small for a deep net. ImageNet features already separate animals, vehicles, and furniture. Fine-tuning a head (then the last blocks) is the method the brief asked for.

**Why freeze BatchNorm in stage 2 (except VGG)?** With a small set, updating BN running stats on 16-image batches can wreck the pretrained scale. VGG16 has no BN in the classic stack, so `freeze_bn=False` there.

**Why not unfreeze the full EfficientNet?** The notebook prints: “Do not unfreeze the full backbone on this dataset — that overfits.”

**Best model:** `best_classification_model` = `EfficientNetB0` (highest recorded test accuracy).

### Detection — YOLOv8m

| Setting | Submitted value | Where |
|---|---|---|
| Variant | `yolov8m.pt` | `src/config.py` `YOLO_MODEL`; notebook 03 |
| Image size | 640 | `YOLO_IMAGE_SIZE`; `imgsz=640` |
| Freeze | `freeze=10` | notebook 03 |
| Epochs (notebook) | 40 | notebook 03 (`patience=15`) |
| Batch (notebook) | 8 | notebook 03 (comment: drop to 4 if T4 OOMs) |
| Optimizer | AdamW | notebook 03 |
| `lr0` | 0.0003 | notebook 03 |
| `lrf` | 0.01 | notebook 03 |
| `close_mosaic` | 10 | notebook 03 |
| `mixup` | 0.1 | notebook 03 (**YOLO training only**) |
| Seed | 42 | notebook 03 |
| Default inference conf | 0.50 | `DEFAULT_CONFIDENCE` |
| Default IoU (NMS) | 0.45 | `DEFAULT_IOU` |

`src/config.py` also lists `YOLO_EPOCHS = 50` and `YOLO_BATCH = 16`. Those are **config defaults**, not the submitted notebook cell. In a viva, quote **notebook 03**: 40 epochs, batch 8, freeze 10, `lr0=0.0003`.

**Why freeze 10?** The notebook says training the full net at a high learning rate erases COCO features. YOLOv8m already knows COCO objects. This subset only has 25 of them and is much smaller, so the early backbone stays frozen and the head (and later blocks Ultralytics unfreezes after layer 10) adapt to this folder layout and class index.

**What YOLO outputs:** for each box, `xyxy`, class id, class name, confidence. NMS removes overlapping boxes of the same class (Ultralytics does this inside `predict`; the ONNX path does it in `_nms_xyxy` **per class**).

**Optional CNN verify** (`verify_crops_with_cnn`): crop each box, classify the crop with the best CNN, add `cnn_class`, `cnn_confidence`, and `agree`. It does **not** delete or move boxes.

**Viva answer:** “Classification answers ‘what is this crop?’ Detection answers ‘where are the objects and what are they?’ YOLO freeze-10 keeps COCO features. CNN verify is a second opinion on the crop, not a second detector.”

### What the examiner may poke

- **Softmax vs sigmoid:** classification is 25-way softmax (one label). YOLO uses per-box class scores; the ONNX path takes `argmax` across 25 logits per box, then NMS.
- **mAP@0.5 vs accuracy:** accuracy is for one crop, one label. mAP is for many boxes on a scene, at IoU 0.5.
- **Why YOLOv8m not n/s/l/x:** the submitted notebook trains `yolov8m.pt`. This repo does not contain a recorded comparison of YOLO sizes. Do not invent one.
- **Webcam / ensemble / MixUp-on-CNNs:** not in the current app or submitted CNN path. YOLO training **does** set `mixup=0.1`.

---

## 7. Preprocessing

### Decisions computed on this subset

`src/preprocess.py` and `Smartvision.ipynb` inspect the stream before filtering. Stored in `metrics.json` → `dataset_decisions`:

| Decision | Stored value | Meaning |
|---|---|---|
| `min_crop_area_px` | 106.41 | 5th percentile of crop areas (`compute_min_crop_area`). Tiny boxes are dropped. |
| `extreme_aspect_share` | 0.352 | Share of crops with aspect &lt; 0.5 or &gt; 2. |
| `use_letterbox` | true | That share ≥ 0.25, so letterbox rather than stretch. |
| `convert_non_rgb` | true | `ensure_rgb`: RGBA composited on black, other modes converted. |
| `clip_out_of_frame` | false | Recorded flag; boxes are still clipped to the image when converting coordinates (`clip_xywh`). |

BBox format is **inferred** (`detect_bbox_format`), not assumed to be COCO `xywh`. Then converted to pixels, then to YOLO `cx, cy, w, h` normalized 0–1.

### Classification crops (training)

From `Smartvision.ipynb`:

1. Keep unique `image_id`s that have at least one crop passing the area filter.
2. Take up to 200 ids per class, stratified shuffle 70 / 15 / 15, seed 42.
3. Expand the box by **`PAD_FRAC = 0.22`** on each side, then clip to the image. (The notebook **heading** says “20% box padding.” The **code** is `0.22`. Quote the code.)
4. Crop, convert to RGB, letterbox-pad to 224×224 with black fill (`ImageOps.pad`, LANCZOS).
5. Save JPEG quality 95.

**Viva answer:** “We letterbox because about 35% of crops were far from square. Stretching would squash people and bottles. Padding 0.22 gives the CNN a little context around the box.”

### Training-time augmentation (CNNs only, train split)

Notebook 02, train pipeline only:

- `RandomFlip("horizontal")`
- `RandomRotation(15/360)`, `fill_mode="nearest"`
- `RandomBrightness(0.20)`, `RandomContrast(0.20)`
- `RandomZoom(0.15)`, `RandomTranslation(0.05, 0.05)`
- saturation 0.7–1.3 and hue ±0.05, then clip to 0–255

Val and test are **not** augmented (except the recorded TTA number: EfficientNet horizontal-flip TTA accuracy 0.816).

YOLO uses Ultralytics’ own training augmentations, including `mixup=0.1` and mosaic until `close_mosaic=10`.

### Inference (the app)

| Path | Steps in `src/pipeline.py` |
|---|---|
| CNN / TFLite | `ensure_rgb` → `resize_crop(..., letterbox=False)` → float32 batch, 0–255. Keras `preprocess_input` lives **inside** the saved model. |
| YOLO `.pt` | RGB numpy array → Ultralytics `predict(conf=, iou=)`. |
| YOLO ONNX | Letterbox to 640 with fill **(114,114,114)**, `/255`, NCHW, run ONNX, decode xywh, map back through pad/scale, clip to original size, per-class NMS. |

**Training vs inference mismatch (say this if asked):** crops were **letterboxed** when written to disk. The app’s `preprocess_for_keras` uses `letterbox=False`, so an uploaded photo is **stretched** to 224×224. Saved training JPEGs are already 224×224 letterboxed, so evaluating those files is consistent with training. A **user upload** of a tall or wide photo is not. That can change the predicted class.

Decode in notebook 02 also does `tf.image.resize` to 224 on files that are already 224×224, which is a no-op on square letterboxed JPEGs.

**Viva answer:** “Train and test crops in the folder used the same letterbox recipe. The live uploader currently stretches to 224. If the examiner asks why a phone photo looks worse than a test JPEG, that is a real reason.”

---

## 8. Training or build procedure

Order (from the notebooks and the current README training section):

1. **`Smartvision.ipynb`** — stream, inspect, EDA, write `smartvision_dataset/` (classification folders + detection images/labels + `data.yaml`). GPU optional. Zip to Drive as `smartvision_dataset.zip`.
2. **`notebooks/02_classification_training.ipynb`** — Colab T4. Unzip. Train four CNNs. Write `*.keras` and classification metrics.
3. **`notebooks/03_yolo_training.ipynb`** — Colab T4. Fine-tune YOLOv8m. Copy best weights to `models/yolov8_best.pt`.
4. **`notebooks/04_comparison_pipeline.ipynb`** — merge metrics, sample pipeline figure, export TFLite from whatever `best_classification_model` is at that moment, attempt YOLO ONNX export.

### CNN recipe (notebook 02)

| Stage | What | Settings |
|---|---|---|
| Data | `tf.data`, JPEG decode, resize 224, float32 0–255 | `BATCH = 16` (comment: 16 is safer on T4 with VGG Flatten; 32 if memory allows) |
| Mixed precision | Forced **`float32`** for every model | `keras.mixed_precision.set_global_policy("float32")` |
| Stage 1 | Frozen (or ResNet last-20) head training | 12 epochs, EarlyStopping patience 5 (EfficientNet patience 4) |
| Stage 2 | Unfreeze last blocks, Adam `1e-5` | VGG 8 layers / 25 epochs; ResNet 40 / 30; MobileNet 40 / 25; EfficientNet 80 / 25 |
| Callbacks | `ModelCheckpoint` on `val_accuracy` (`save_best_only`), `EarlyStopping` restore best, `ReduceLROnPlateau` on `val_loss` factor 0.5 patience 3, `min_lr=1e-7` | |
| EfficientNet stage 1 LR | `1e-3` | notebook cell |

Config’s `CLASSIFICATION_EPOCHS = 25` and `CLASSIFICATION_BATCH = 32` are defaults. The submitted notebook uses batch **16** and the epoch counts in the table above.

### YOLO recipe (notebook 03)

See the settings table in section 6. Target written in the notebook: **val mAP@0.5 > 0.75**. JSON flag `meets_map50_floor: true`.

### Why these choices (short)

- **Two stages:** first teach a 25-way head without wrecking ImageNet filters; then gently adapt the last blocks at `1e-5`.
- **Batch 16:** VGG Flatten is memory-heavy on a T4.
- **float32 policy:** EfficientNet + mixed precision is easy to get wrong (loss scale, softmax dtype). The notebook pins float32.
- **YOLO freeze-10 + low `lr0`:** keep COCO backbone; only adapt to 25 classes and this folder.
- **TFLite / ONNX:** Streamlit Cloud free RAM is described in `requirements.txt` as about **2.7 GB**; TensorFlow and PyTorch do not install on that default Python. Export is for the demo, not for the accuracy number.

**Caveat:** `metrics.json` `quantization.original_mb` is **172.85**, which equals **ResNet50** `model_size_mb`, not EfficientNetB0’s **41.20**. TFLite size is **24.45 MB**. Notebook 04 sets `original_mb` from `best_classification_model` at export time. Do not claim that 172.85 proves the TFLite file is EfficientNet. The app treats `best_cnn_dynamic.tflite` as the EfficientNetB0 fallback (`keras_available`). This README does not reverse-engineer the TFLite graph.

---

## 9. How the main output is produced at runtime

### Classification page

1. User selects models and uploads JPEG / PNG / WEBP / BMP (`ALLOWED_IMAGE_TYPES`).
2. Image is opened with PIL. Empty or unreadable files error out.
3. `classify_all_models` runs each selected model.
4. For each model: preprocess → softmax vector → top-5 `{class, index, confidence}`.
5. UI shows top-1 metric and a bar chart of those five scores.

On Streamlit Cloud, `running_on_cloud()` is true if `SPACE_ID` is set or `/mount/src` exists. The page then defaults to EfficientNetB0 (TFLite) and tells you the other three need TensorFlow locally.

**What affects the class:** the pixels after RGB convert + 224 resize (stretched), the weight file, and (on cloud) TFLite quantization.

**What is only displayed:** the bar chart, the “Highest test accuracy” caption, sidebar credit. They do not change the softmax.

### Detection page

1. User uploads a **scene** and sets **confidence** (slider 0.10–0.90, default 0.50). IoU is **not** on the slider; the code uses `DEFAULT_IOU = 0.45`.
2. `detect_objects`: Ultralytics if `.pt` + ultralytics exist, else ONNX.
3. Optional checkbox: `verify_crops_with_cnn` with `best_classification_model`.
4. `draw_detections` paints boxes and labels. The table lists class and confidence (and CNN columns if verify is on).

**What affects the boxes:** the image, YOLO weights, confidence threshold, IoU (fixed unless you change code), and NMS.

**What does not change the boxes:** CNN verify, colours, the table, the caption “n objects above x%.”

**Viva answer:** “The slider drops low-score boxes. Verify only adds a CNN label on the same crop. The drawing function never changes geometry.”

### Performance page

Reads `reports/metrics.json` and PNGs under `reports/figures/`. Grouped Altair bars for accuracy vs macro F1 (0–1). Top-5 is shown as “—” when null (EfficientNet). If `n_test` differs across models, the page prints that.

Home metrics: “CNN test accuracy” is EfficientNet’s test accuracy. “YOLO mAP@0.5” is `yolo.map50`, which is the **validation** 0.763, not the nested test 0.758.

---

## 10. Evaluation

All numbers below are from `reports/metrics.json` unless noted. Inference milliseconds and YOLO FPS are stored in that file. The JSON **does not name the GPU or CPU** used for those timings. Notebooks 02 and 03 are written for a **Colab T4**. Do not treat 99.8 ms or 30.6 FPS as a laptop number.

### Classification (test)

| Model | Accuracy | Macro F1 | Top-5 | Inference (ms) | Size (MB) | `n_test` |
|---|---|---|---|---|---|---|
| VGG16 | 0.669 | 0.669 | 0.912 | 27.6 | 253.5 | 375 |
| ResNet50 | 0.765 | 0.764 | 0.936 | 28.6 | 172.9 | 375 |
| MobileNetV2 | 0.685 | 0.685 | 0.920 | 46.7 | 28.0 | 375 |
| EfficientNetB0 | **0.807** | **0.80** | *not recorded* (`null`) | 99.8 | 41.2 | **750** |

EfficientNet extra: `tta_hflip_accuracy = 0.816`. `reports/efficientnet_80.json` repeats 0.8067, TTA 0.816, `n_test=750`, `meets_80: true`.

Macro precision / recall for EfficientNet are stored as **0.81** / **0.81** (two-decimal rounding in the JSON).

### What each metric means — and what it does not

| Metric | Means | Does not mean |
|---|---|---|
| **Accuracy** | Fraction of test **crops** whose top-1 class is correct. | Performance on full scenes, or that every class is equally good. |
| **Macro precision / recall / F1** | Unweighted mean over 25 classes. | The same as accuracy if classes were imbalanced; here each EfficientNet class has support 30, so accuracy and macro recall match at two decimals. |
| **Top-5** | True class in the five highest softmax scores. | A usable UI prediction. The app still shows top-1 as the answer. |
| **Inference (ms)** | Time stored from that eval run. | Cloud TFLite latency, or your demo PC. |
| **Model size (MB)** | File size recorded at eval. | RAM at runtime. |
| **mAP@0.5** | Mean average precision over 25 classes with IoU ≥ 0.5 (Ultralytics). | Pixel-perfect boxes. mAP@0.5:0.95 is stricter (val **0.566**, test **0.576**). |
| **YOLO precision / recall** | Val P **0.782**, R **0.660**; test P **0.726**, R **0.669**. | Classification accuracy. |
| **FPS 30.59** | Stored with the YOLO metrics. | Guaranteed live FPS in Streamlit, especially ONNX on CPU. |
| **`meets_map50_floor`** | Val mAP@0.5 is above 0.75. | Test mAP (test is 0.758, also above 0.75, but the flag is attached to the val-oriented report). |

**Viva answer:** “80.7% is EfficientNet top-1 on 750 letterboxed crops. 76.3% is YOLO val mAP@0.5, not classification accuracy. I will not average the four CNN accuracies into one headline.”

### Weak cases (from the JSON)

**EfficientNet per-class F1** (support 30 each), lowest:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| chair | 0.68 | 0.43 | **0.53** |
| couch | 0.55 | 0.57 | **0.56** |
| bench | 0.71 | 0.67 | 0.69 |
| bed | 0.76 | 0.63 | 0.69 |

Highest EfficientNet F1 includes airplane **0.95**, traffic light **0.95**, elephant **0.94**, stop sign **0.94**, horse **0.93**, pizza **0.92**.

**YOLO per-class AP@0.5**, lowest:

| Class | AP@0.5 |
|---|---|
| potted plant | 0.570 |
| couch | 0.571 |
| motorcycle | 0.610 |
| bicycle | 0.619 |
| bench | 0.620 |
| bottle | 0.620 |

Highest YOLO AP@0.5 includes cat **0.954**, airplane **0.948**, horse **0.922**, dog **0.913**.

VGG on the **375**-image test set has a very weak **car** F1 (**0.30**). That is a different test set than EfficientNet’s. Do not compare class F1 across those two tables as if they were the same 750 images.

**Why chair / couch?** They are visually similar indoor furniture, often occluded, and share context (living rooms). The JSON does not prove a confusion-matrix cell; the EfficientNet matrix PNG is in `reports/figures/cm_efficientnetb0.png` if the examiner wants to see it. Do not quote a percentage from the PNG unless you have read the numbers off `metrics.json`.

---

## 11. Limitations and honest caveats

1. **Two classification test sets.** EfficientNet 80.7% on 750 images; the other three CNNs on 375. You cannot rank all four on one plot and call it a single experiment.
2. **Test images come from COCO train.** Hold-out is real, but it is not official COCO val.
3. **Inference stretch vs training letterbox** for live uploads (`letterbox=False` in `preprocess_for_keras`).
4. **EfficientNet Top-5 is `null`.** Do not invent one. TTA 81.6% is horizontal flip only, recorded separately.
5. **Chair and couch** are the weakest EfficientNet classes; **couch** and **potted plant** are the weakest YOLO APs.
6. **Cloud demo ≠ local demo.** Cloud: TFLite + ONNX. Local: Keras + Ultralytics. Scores can differ slightly because of quantization and the ONNX NMS path.
7. **TFLite `original_mb` does not match EfficientNet’s Keras size.** See section 8.
8. **No webcam** in `app.py` navigation. Bonus webcam is not part of the current UI. `__pycache__/pages/4_Live_Webcam` is leftover cache, not a page.
9. **No CNN ensemble** in the submitted app.
10. **CNN MixUp is not the submitted classification recipe.** YOLO training uses `mixup=0.1`.
11. **IoU is not user-facing.** Changing the slider is confidence only.
12. **Home YOLO number is val mAP**, not test mAP.
13. **`SmartVision AI.md` expected tables** (for example “EfficientNet 88–93%”) are **brief targets**, not this repo’s measurements. Quote `metrics.json`.
14. **Detection set size** is not in the metrics files.
15. **Dataset folder is not in git**, so a clone cannot re-train until Colab rebuilds it.
16. **Hugging Face Spaces:** Docker/Gradio Spaces are not free for this app (see existing deploy note). Streamlit Community Cloud is the intended host. A `Dockerfile` remains for a Docker-style Space if a paid plan is used.
17. **`PAD_FRAC` is 0.22**, not the “20%” in some notebook titles.

**Future work (only what follows from the above):** re-evaluate all four CNNs on the same 750-crop test; letterbox live uploads; re-export TFLite from the current best Keras file and rewrite `original_mb`; record hardware next to ms/FPS; expose IoU in the UI if needed. Do not promise webcam or ensembles unless you add them.

---

## 12. Viva questions and short model answers

### Definitions

**What is transfer learning?**  
“I start from ImageNet weights instead of random weights, replace the 1000-way head with a 25-way softmax, and train that head, then some last blocks, on my crops.”

**What is fine-tuning?**  
“After the head learns, I unfreeze the last N backbone layers at a much lower learning rate, here `1e-5`, so I adapt features without wiping ImageNet.”

**What is a bounding box?**  
“A rectangle around an object. We store YOLO labels as normalized center-x, center-y, width, height.”

**What is IoU?**  
“Intersection over union of two boxes. YOLO mAP@0.5 counts a detection as a hit if IoU with a ground-truth box is at least 0.5 and the class matches. NMS uses IoU to drop duplicate boxes.”

**What is NMS?**  
“Non-maximum suppression: keep the highest-score box, drop other boxes of the same class with IoU above the threshold, default 0.45 here.”

**What is mAP@0.5?**  
“Mean, over the 25 classes, of that class’s average precision at IoU 0.5. It is a detection metric, not crop accuracy.”

**What is mAP@0.5:0.95?**  
“The same idea averaged over IoU thresholds from 0.5 to 0.95. Ours is about 0.57, so boxes are often roughly right but not tight.”

**What is softmax?**  
“A vector of 25 positive numbers that sum to 1. The largest is top-1. That is classification, not YOLO’s many boxes.”

**What is macro F1?**  
“For each class, F1 is the harmonic mean of precision and recall. Macro F1 averages those 25 F1s equally.”

**What is letterbox?**  
“Resize the crop so the long side fits 224, pad the short side with black, so aspect ratio is kept.”

**What is TFLite / ONNX here?**  
“Exported graphs so Streamlit Cloud can run without TensorFlow or PyTorch. TFLite is the classifier fallback; ONNX is the detector fallback.”

### Why this way?

**Why 25 classes and no `train`?**  
“That is the brief. Config asserts both.”

**Why stream Hugging Face instead of downloading all of COCO?**  
“We only need 25 classes and a few thousand images. Streaming plus a buffer of 240 per class is enough to filter down to 200.”

**Why 200 per class, not all of COCO?**  
“Capstone scale and Colab time. The quality filter needs a buffer of 240 so 200 still remain.”

**Why 70 / 15 / 15 and seed 42?**  
“Most data for training; enough val for early stopping; a held-out test. Seed 42 is in config so the split is repeatable.”

**Why four CNNs?**  
“The brief required VGG16, ResNet50, MobileNet, EfficientNet. We can talk accuracy versus size: MobileNet is 28 MB, VGG is 254 MB, EfficientNet is the most accurate on its 750-image test.”

**Why EfficientNet as default?**  
“Highest test accuracy in `metrics.json`. I will add: that test set is larger and later than the other three.”

**Why freeze-10 YOLO instead of full-net high LR?**  
“Notebook 03: a high LR on the full net erases COCO features. Freeze-10 plus `lr0=0.0003` kept val mAP@0.5 at 0.763.”

**Why not report 88% EfficientNet from the brief document?**  
“That was a target in `SmartVision AI.md`, not a measured number. Measured is 80.7%.”

**Why letterbox?**  
“35% of crops had extreme aspect ratios. Stretching would distort them.”

**Why BatchNorm frozen?**  
“Small batches would update BN statistics badly. VGG has no BN, so we did not freeze BN there.”

**Why is cloud different from my laptop?**  
“Free Cloud Python cannot install TensorFlow/PyTorch; RAM is tight. So TFLite and ONNX.”

**Does CNN verify improve mAP?**  
“No. It is not in the mAP calculation. It only labels the crop in the UI.”

**Is 80.7% comparable to VGG 66.9%?**  
“Not on a single test set. Different `n_test`. I would re-run VGG on the 750-crop test before claiming a ranking.”

**What if they ask for webcam?**  
“It is not in the current application. I can show upload-based detection instead.”

---

## 13. Setup and how to run

Weights are Git LFS (`*.keras`, `*.pt`, `*.tflite`, `*.onnx` in `.gitattributes`). Clone with LFS, or pointers will be tiny text files and the app will fail to load models.

### Local (all four CNNs + Ultralytics)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-local.txt
git lfs pull
streamlit run app.py
```

On macOS/Linux activation is `source .venv/bin/activate`.

Browser: the Streamlit URL printed in the terminal (usually `http://localhost:8501`).

### Cloud-like local (TFLite + ONNX only)

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Training (Google Colab T4 for 02 and 03)

1. `Smartvision.ipynb` — dataset. CPU is enough.
2. `notebooks/02_classification_training.ipynb` — four CNNs.
3. `notebooks/03_yolo_training.ipynb` — YOLOv8m freeze-10.
4. `notebooks/04_comparison_pipeline.ipynb` — charts, TFLite, ONNX.

Those notebooks expect `MyDrive/smartvision_dataset.zip` when `IN_COLAB` is true.

### Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io), GitHub login.
2. Create app: repository `sumathis15/SmartVision_AI`, branch `main`, main file `app.py`.
3. If an old failed app is stuck on `libglib2.0-0`, **delete the app and create a new one**. Reboot often keeps the first failed log. This repo has **no** `packages.txt`.
4. Wait for pip. A healthy log should **not** mention `libglib2.0-0` or `packages.txt`.

Hugging Face Docker/Gradio Spaces need a paid plan for this stack. Use Streamlit Cloud for the free demo.

### Common failures

| Symptom | Likely cause | What to do |
|---|---|---|
| Models missing / tiny files in `models/` | Git LFS not pulled | `git lfs install` then `git lfs pull` |
| Only EfficientNet runs | Installed `requirements.txt` without TensorFlow | Local: `pip install -r requirements-local.txt` |
| `No classification weights` | `models/*.keras` or TFLite absent | Copy from Colab / LFS |
| `Missing YOLO weights` | No `.pt` with ultralytics and no `.onnx` | LFS pull `yolov8_best.onnx` and/or `.pt` |
| Empty upload error | Zero-byte file | Choose a real JPEG/PNG |
| Unreadable image | Not an image | JPG or PNG |
| No boxes | Confidence too high, or class outside the 25 | Lower the slider; use a COCO-like scene |
| Cloud install death / old apt error | Leftover `packages.txt` app | Delete and recreate the Streamlit app |
| Cannot re-train | `smartvision_dataset/` not in git | Run `Smartvision.ipynb` |
| Sidebar used to say “app” | Fixed: `app.py` sets `st.Page(..., title="Home")` | Current code |

Max upload size in `.streamlit/config.toml` is **12** MB.

---

## 14. Repository layout

```
Smart_Vision_AI/
├── app.py                         # Streamlit entry; st.navigation titles
├── home.py                        # Home page
├── pages/
│   ├── 1_Image_Classification.py
│   ├── 2_Object_Detection.py
│   ├── 3_Model_Performance.py
│   └── 4_About.py
├── src/
│   ├── config.py                  # 25 classes, paths, splits, defaults
│   ├── preprocess.py              # RGB, bbox, letterbox, split
│   ├── models.py                  # Keras builders
│   ├── pipeline.py                # classify, detect, draw, TFLite/ONNX
│   ├── ui.py                      # CSS, LinkedIn credit, load_metrics
│   └── visualize.py
├── notebooks/
│   ├── 02_classification_training.ipynb
│   ├── 03_yolo_training.ipynb
│   └── 04_comparison_pipeline.ipynb
├── Smartvision.ipynb              # dataset + EDA
├── models/                        # Git LFS weights (see models/README.md)
├── reports/
│   ├── metrics.json               # numbers the app displays
│   ├── yolo_metrics.json
│   ├── classification_metrics.json
│   ├── efficientnet_80.json
│   └── figures/                   # confusion matrices, charts
├── requirements.txt               # cloud: Streamlit, ONNX Runtime, LiteRT
├── requirements-local.txt         # TensorFlow, Ultralytics, training extras
├── Dockerfile                     # Python 3.10 Streamlit server (HF-style)
├── .streamlit/config.toml
├── .gitattributes                 # LFS
├── .gitignore                     # dataset, private notebooks
└── SmartVision AI.md              # assignment brief (targets, not results)
```

Scratch files listed in `.gitignore` (`GUIDE.md`, `notebooks/05_efficientnet_80.ipynb`, `notebooks/retrain_all_colab.ipynb`) are **not** the public training path. Quote `02` and `03`.

---

## 15. Glossary

| Term | Meaning in this project |
|---|---|
| **COCO** | Common Objects in Context. Source of images and boxes. |
| **Class** | One of the 25 names in `CLASS_NAMES`. |
| **Crop** | Pixels inside a (padded) box, saved at 224×224 for CNN training. |
| **Transfer learning** | Reuse ImageNet (or COCO YOLO) weights; train a new head / last blocks. |
| **Backbone** | Convolutional feature extractor with `include_top=False`. |
| **Head** | Dense layers + 25-way softmax (CNN) or YOLO detect layers. |
| **Softmax** | 25 scores that sum to 1 for one crop. |
| **Top-1 / Top-5** | Highest class; true class in the top five. |
| **Macro F1** | Unweighted mean of per-class F1. |
| **Letterbox** | Aspect-preserving resize plus pad. |
| **NMS** | Drop overlapping same-class boxes. |
| **IoU** | Overlap of two boxes, 0 to 1. |
| **mAP@0.5** | Detection mean average precision at IoU 0.5. |
| **YOLOv8m** | Ultralytics medium YOLO; submitted detector. |
| **freeze=10** | First 10 YOLO modules frozen while fine-tuning. |
| **TFLite** | Quantized CNN graph for Cloud. |
| **ONNX** | Exported YOLO graph for Cloud. |
| **Val vs test** | Val for checkpoints; test for the reported CNN / YOLO test numbers. |
| **CNN verify** | Re-classify a YOLO crop; display only. |

---

## 16. Demo guide

### Checks before you leave for the viva

- `git lfs pull` done; `models/` files are large, not 100-byte pointers.
- `reports/metrics.json` opens and shows EfficientNet ~0.807 and YOLO `map50` ~0.763.
- Decide **local** (`requirements-local.txt`) vs **cloud URL**. Local shows four CNNs. Cloud shows TFLite EfficientNet + ONNX YOLO.
- Pick **two images** you own: (1) a close-up of one object in the 25 classes; (2) a scene with several of those classes. Do not use a random meme with classes outside the list.
- Laptop charged; browser zoom normal; Streamlit already installed in the venv.

### Start command

```bash
.venv\Scripts\activate
streamlit run app.py
```

Wait until the local URL appears. Do not start talking until Home shows “Best CNN EfficientNetB0” and a YOLO mAP.

### What to show (about 3–4 minutes)

1. **Home** — 25 classes, best CNN, accuracy, YOLO mAP. Say that mAP on this page is **validation** 76.3%.
2. **Image Classification** — upload the close-up. If local, leave several models selected and compare top-1. If cloud, EfficientNet only is expected.
3. **Object Detection** — upload the scene. Start at confidence 0.50. If duplicates, raise the slider. Optionally tick “Verify crops with best CNN” and say it does not move boxes.
4. **Model Performance** — table, grouped accuracy/F1 bars, confusion matrices, per-class YOLO AP. Point at chair/couch (CNN) and couch/potted plant (YOLO). Mention `n_test` 750 vs 375 if the caption is on screen.
5. **About** — class list and architecture table if they want a static summary.

### What to say (short)

“This is a 25-class COCO subset. EfficientNetB0 is 80.7% on 750 quality crops. YOLO val mAP@0.5 is 76.3%, test 75.8%. Cloud uses TFLite and ONNX; my laptop can run all four Keras nets.”

### What not to do

- Do not quote `SmartVision AI.md` expected 88–93% as if you achieved it.
- Do not say all four CNNs were tested on 750 images.
- Do not open webcam (there is none).
- Do not drag a 20 MB photo (upload cap 12 MB).
- Do not lower confidence to 0.10 on a crowded photo and then look surprised at duplicate boxes.
- Do not claim CNN verify “improves accuracy” of YOLO.
- Do not invent a Top-5 for EfficientNet.
- Do not start training notebooks during the demo.

---

## 17. Shorter viva flow script

Examiners interrupt. Keep each spoken block to a few sentences. If they cut you off, jump to the matching follow-up rather than restarting.

### Opening (about 40 seconds)

“This project is SmartVision AI, a 25-class computer vision system on a COCO subset. I do two tasks: classify a single object crop with four transfer-learning CNNs, and detect those objects in a full image with YOLOv8m. The app is Streamlit. The submitted classifier is EfficientNetB0 at 80.7 percent test accuracy on 750 crops. The detector’s validation mAP at 0.5 is 76.3 percent, and the test mAP is 75.8 percent.”

**Likely follow-up:** “Why 25 classes?”  
“The brief specified these 25 names and excluded the class train. That list is in `src/config.py`.”

**Likely follow-up:** “Is 80% on the same test as YOLO?”  
“No. 80.7% is crop classification. 76.3% is detection mAP. They are different jobs.”

### Data (if they have not interrupted)

“I streamed `detection-datasets/coco` from Hugging Face, train split, then made my own 70/15/15 split with seed 42. Target is 200 quality crops per class. Tiny boxes below about 106 pixels area were dropped. About 35 percent of crops were far from square, so I letterboxed to 224. The raw folder is not in git; weights and `metrics.json` are.”

**Likely follow-up:** “Official COCO val?”  
“No. Hold-out from the streamed train split.”

**Likely follow-up:** “Why 200?”  
“Enough for transfer learning on Colab, with a buffer of 240 so the quality filter can still leave 200.”

### Model (if they have not interrupted)

“Each CNN starts from ImageNet. I train a new 25-way head, then unfreeze last blocks at 1e-5. EfficientNet opens the last 80 layers with BatchNorm frozen. YOLO is YOLOv8m with freeze 10 and learning rate 0.0003 so I do not erase COCO features.”

**Likely follow-up:** “Why not train YOLO from scratch?”  
“The subset is small. COCO-pretrained YOLOv8m already localizes these objects.”

**Likely follow-up:** “Why EfficientNet beat VGG?”  
“EfficientNet is 80.7% on 750 images. VGG is 66.9% on 375 images. I will not pretend that is one leaderboard. On the numbers we have, EfficientNet is the submitted best, and VGG is the largest file at 254 MB.”

### Runtime (if they ask “how does the app work?”)

“Upload goes to PIL, RGB, then either the CNN at 224 or YOLO at 640. Confidence 0.5 drops weak boxes. The performance page only reads JSON.”

### If they attack a weakness

Chair/couch: “Lowest EfficientNet F1, 0.53 and 0.56. Similar furniture.”  
Letterbox: “Training crops are letterboxed; live upload currently stretches. That is a real gap.”  
Cloud: “TFLite and ONNX because TensorFlow would not install on free Cloud Python.”

### Memory card (glance, do not read as a speech)

```
25 classes, no train
HF coco train → our 70/15/15 seed 42
200/class target; letterbox; PAD_FRAC 0.22
EffNet 80.7% n=750  |  others n=375
YOLO m  freeze-10  val mAP50 0.763  test 0.758
Chair/couch weak; plant/couch YOLO AP ~0.57
Cloud = TFLite + ONNX
Verify ≠ NMS ≠ mAP
Home mAP = VAL
Do not quote brief 88%
```

---

## 18. Detailed explanation script

Use this **only** when the examiner says to explain the project in detail and then stays quiet. Read the quoted lines in order. Do not wait for a question. After the closing summary, **stop**. Do not invent extra topics.

### Spoken script (full)

“Good morning. I am going to explain SmartVision AI as it exists in the repository, from the task through to the demo.”

“The project is a 25-class computer vision system built on a subset of COCO. It does two related jobs. Classification takes one object crop and predicts one label with a CNN. Detection takes a full scene and predicts many labelled boxes with YOLO. Both jobs use the same 25 names, in a fixed order, and the class train is not included because that is what the brief required.”

“I needed a dataset that I could actually train on Colab, not the whole of COCO. So I stream detection-datasets/coco from Hugging Face, using the train split. I inspect the real schema first: bounding-box format, image modes, and crop areas. I do not assume COCO xywh without checking. I collect a buffer of 240 images per class, drop tiny crops using a cutoff taken from the 5th percentile of areas — that stored value is about 106 pixels — and then keep 200 images per class. I split 70 percent train, 15 percent validation, 15 percent test, with seed 42. That test set is a hold-out from the streamed train split. It is not the official COCO validation set.”

“Classification images are object crops. I expand each box by PAD_FRAC 0.22, clip to the image, convert to RGB, and letterbox to 224 by 224 with black padding. I letterbox because about 35 percent of crops were much wider or taller than square, and stretching would distort them. Detection images are full scenes with YOLO text labels, class index 0 to 24, and a data.yaml with nc 25. The raw dataset folder is gitignored because it is large. What I ship is the notebooks, the code, Git LFS weights, and reports/metrics.json.”

“For classification I use transfer learning, which the brief asked for: VGG16, ResNet50, MobileNetV2, and EfficientNetB0, all ImageNet-pretrained. Each model has its own preprocess_input layer inside the graph, so I feed 0 to 255 RGB. I train in two stages on Colab T4. Stage 1 trains a new 25-way softmax head with the backbone frozen, or almost frozen. Stage 2 unfreezes only the last blocks at Adam 1e-5. EfficientNet unfreezes the last 80 layers and keeps BatchNorm frozen, because a small batch would wreck pretrained BN statistics. VGG has no BatchNorm, so BN freeze does not apply there. I use early stopping and checkpoints on validation accuracy. The notebook says not to unfreeze the full EfficientNet backbone on this dataset because it overfits. Batch size in that notebook is 16, which is safer on a T4 with VGG’s flatten layer.”

“The submitted EfficientNet test accuracy is 80.7 percent on 750 quality-crop test images, with macro F1 0.80. Horizontal-flip test-time augmentation is recorded at 81.6 percent. Top-5 was not stored for EfficientNet, so I will not invent one. VGG, ResNet, and MobileNet were evaluated on a 375-image test split, at 66.9, 76.5, and 68.5 percent. I will not present those four numbers as one test set. EfficientNet is stored as best_classification_model because it has the highest test accuracy we recorded.”

“For detection I fine-tune YOLOv8m from yolov8m.pt. I freeze 10 modules, train 40 epochs, batch 8, AdamW, lr0 0.0003, image size 640. Mixup 0.1 is a YOLO training setting, not my CNN recipe. I freeze the backbone because a high learning rate on the full net erases COCO features, and this subset is small. Validation mAP at 0.5 is 0.763, which meets the brief floor of 0.75. Test mAP at 0.5 is 0.758. mAP at 0.5 to 0.95 is about 0.57, so localization is looser than the 0.5 criterion.”

“Preprocessing must match, because a CNN is not invariant to how you resize. Training crops were letterboxed. The saved test JPEGs are already 224 square, so evaluating those files matches training. The live app currently resizes uploads with letterbox false, which stretches. That is a real limitation if I demo a tall phone photo.”

“At runtime the Streamlit app loads weights. It does not train. On my machine TensorFlow runs the four keras files and Ultralytics runs yolov8_best.pt. On Streamlit Community Cloud we could not install TensorFlow or PyTorch on the default Python, and RAM is tight, so the hosted demo runs EfficientNet as TFLite and YOLO as ONNX, with NMS implemented in Python for ONNX. The confidence slider, default 0.5, drops weak boxes. IoU 0.45 is used in code but is not on the slider. Optional CNN verify re-classifies each crop and shows whether it agrees. It does not change the boxes and it is not part of mAP.”

“Evaluation metrics: accuracy is the fraction of test crops with the correct top-1 class. Macro F1 treats every class equally. mAP is only for detection. Inference milliseconds and 30.6 FPS are stored in JSON without a hardware name; the training notebooks are written for a T4, so I will not claim those timings on this laptop. Weak classes: EfficientNet chair F1 0.53 and couch 0.56; YOLO weakest AP around 0.57 on couch and potted plant. That is expected for similar furniture and cluttered plants.”

“Limitations I accept: two different CNN test sizes; test data drawn from COCO train; live letterbox mismatch; EfficientNet top-5 missing; TFLite original_mb in JSON matching ResNet’s keras size, so I will not over-claim what the TFLite file is; no webcam in the current app; home page YOLO figure is validation mAP, not test. Future work that actually follows from this is to re-evaluate all four CNNs on the same 750 crops, letterbox the live uploader, and re-export TFLite from the current best keras file.”

“To close: SmartVision AI is a 25-class COCO-subset system with four transfer-learning CNNs and a freeze-10 YOLOv8m detector, with EfficientNetB0 at 80.7 percent on 750 crops and YOLO val mAP at 0.5 of 76.3 percent, served in Streamlit, with a light TFLite and ONNX path for cloud. That is the project as implemented.”

**Stop here. Do not add extra topics.**

### If the examiner stays silent after you stop

“If you would like, I can show a live classification and detection demo, or go deeper into the freeze-10 YOLO recipe or the two-stage EfficientNet fine-tune.”

### Five-sentence version (“briefly”)

“SmartVision AI classifies and detects 25 COCO classes, with no class train. I streamed COCO from Hugging Face, kept 200 quality crops per class, and split 70/15/15 with seed 42. I fine-tuned four ImageNet CNNs; EfficientNetB0 is 80.7 percent on 750 test crops, while the other three CNNs were scored on 375 images. I fine-tuned YOLOv8m with freeze 10; val mAP at 0.5 is 76.3 percent and test is 75.8 percent. A Streamlit app serves them, using TFLite and ONNX on Cloud, and I would not mix those detection and classification numbers or quote the brief’s higher target accuracies as results.”

---

## 19. Deep learning and computer vision concepts

Every concept this project actually uses, with a short viva answer. Quote notebook 02 / 03 and `reports/metrics.json` when they ask for numbers.

### How to use this section

If they ask one word, answer in two sentences: the meaning, then where we used it. The two questions that already came up:

**Activation:** “Hidden Dense layers use ReLU. The classifier output uses softmax over 25 classes.”

**Dropout:** “Dropout randomly drops units while training so the head does not memorize. Rates are 0.5, 0.4, 0.3, and 0.4 for VGG, ResNet, MobileNet, and EfficientNet. It is off during the demo.”

---

### A. AI, machine learning, and the task

**What is artificial intelligence?**  
“A system that does a task that normally needs human judgement. Here it labels objects in images.”

**What is machine learning?**  
“The model learns patterns from labelled examples instead of hand-written rules. Our labels are the 25 class names.”

**What is deep learning?**  
“Machine learning with many stacked layers. We use deep CNNs for crops and YOLOv8m for full scenes.”

**What is computer vision?**  
“Teaching a computer to read images. This project does classification and object detection.”

**What is supervised learning?**  
“Training with inputs and known answers. Each crop has a class. Each detection image has boxes plus classes.”

**What is image classification?**  
“One image in, one class out. We classify a single object crop into one of 25 names.”

**What is object detection?**  
“Find every object and name it. YOLO returns many boxes, each with a class and a confidence.”

**What is multi-class classification?**  
“Exactly one class from a list. Softmax picks one of 25. Multi-label would allow several classes at once; we do not do that for crops.”

**What is a class / label?**  
“The name we want the model to predict. The 25 names and their order live in `src/config.py`. That order is the softmax index and the YOLO class id.”

**Why is `train` not a class?**  
“The brief listed 25 names and excluded `train`. Config asserts that.”

---

### B. Dataset and labels

**What is COCO?**  
“Common Objects in Context. A large public set of everyday photos with boxes. We use a 25-class subset.”

**What is Hugging Face Datasets?**  
“A library that can stream a public dataset. We stream `detection-datasets/coco`, train split, instead of downloading all of COCO.”

**What is streaming?**  
“Read examples one by one. We collect a buffer of 240 images per class, then keep 200 after the quality filter.”

**What is EDA?**  
“Exploratory Data Analysis. Before saving files, `Smartvision.ipynb` checks image modes, box sizes, aspect ratios, class counts, and objects per image.”

**What is a crop?**  
“The pixels inside an object box. Classification trains on those crops, saved at 224×224.”

**What is a bounding box?**  
“A rectangle around an object. Classification uses it to cut the crop. Detection predicts new boxes.”

**What is xywh?**  
“Box as left-x, top-y, width, height. COCO often uses this in pixels.”

**What is xyxy?**  
“Box as two corners: x1, y1, x2, y2. The app draws YOLO boxes in this form.”

**What is YOLO label format?**  
“One text line per object: class id, then center-x, center-y, width, height, all normalized 0 to 1.”

**What is `data.yaml`?**  
“YOLO’s dataset config: image folders, `nc: 25`, and the class names.”

**Why infer the box format?**  
“`detect_bbox_format` looks at real samples. We convert to pixels, then to YOLO format. We do not assume COCO xywh without checking.”

**What is clipping a box?**  
“`clip_xywh` cuts the box to the image. A box with no remaining area is dropped.”

**What is the quality crop filter?**  
“Tiny boxes are dropped. The cutoff is the 5th percentile of crop areas on this subset, stored as about 106 pixels.”

**What is a percentile?**  
“A value below which that share of the data sits. The 5th percentile area is smaller than 95% of the crops.”

**What is aspect ratio?**  
“Width divided by height. About 35% of crops had aspect below 0.5 or above 2, so we letterboxed.”

**What is a stratified split?**  
“Split each class separately so train, val, and test keep the same 25 names. Ratios are 70 / 15 / 15.”

**What is a random seed?**  
“A fixed start for shuffling. Seed 42 makes the split and training runs repeatable.”

**What is class balance?**  
“Each class has a similar number of images. We target 200 crops per class so no class dominates.”

**Train, val, and test?**  
“Train updates weights. Val chooses checkpoints and early stopping. Test is the held-out score we report.”

**Is our test set official COCO val?**  
“No. We hold out 15% of the streamed COCO train split, seed 42.”

**What is `image_id` uniqueness?**  
“Detection writes each scene once. Classification can take several crops from one scene, one per class.”

---

### C. Image preprocessing

**What is a pixel?**  
“One colour sample in the image. A 224×224 RGB crop has 224 × 224 × 3 numbers.”

**What is RGB?**  
“Red, green, blue. Models expect 3 channels. `ensure_rgb` converts other modes. RGBA is pasted on black.”

**What is a colour mode?**  
“How PIL stores the image, such as RGB, RGBA, or L. EDA counted the modes in the stream.”

**What is resize?**  
“Change the image to the model’s input size. CNN uses 224. YOLO uses 640.”

**What is LANCZOS / bilinear?**  
“Resize filters. Training crops and CNN inference use LANCZOS. YOLO ONNX letterbox uses bilinear.”

**What is letterbox?**  
“Resize so the long side fits, then pad the short side. Aspect ratio stays. Training crops pad with black. YOLO ONNX pads with grey 114.”

**What is stretch resize?**  
“Force the image to a square and ignore aspect ratio. Live CNN upload currently does this (`letterbox=False`).”

**What is box padding (`PAD_FRAC`)?**  
“Grow the box by 0.22 on each side before cropping, then clip to the image. The CNN sees a little background around the object.”

**What is normalization?**  
“Scale pixel values to the range the network expects. Saved CNN models already contain each backbone’s `preprocess_input`. The app feeds 0–255 RGB.”

**What is `preprocess_input`?**  
“The ImageNet recipe for that backbone, such as VGG mean subtraction or MobileNet scaling to −1…1. It is a layer inside the Keras model.”

**Why not use `IMAGENET_MEAN` / `IMAGENET_STD` in the app?**  
“Those constants sit in config and are unused at inference. Each model’s own `preprocess_input` does the scaling.”

**What is NHWC vs NCHW?**  
“Channel order. Keras uses NHWC: batch, height, width, channels. YOLO ONNX uses NCHW: batch, channels, height, width.”

**What is JPEG quality 95?**  
“How strongly the crop is compressed when saved. Higher quality keeps more detail.”

**What is Pillow (PIL)?**  
“The image library the app uses to open, convert, crop, resize, and draw boxes.”

**What is OpenCV?**  
“A computer-vision library. Ultralytics YOLO depends on it. The Streamlit pipeline itself opens images with Pillow.”

---

### D. Data augmentation

**What is data augmentation?**  
“Random changes to training images so the model sees more variety. The label stays the same. Val and test stay clean.”

**Horizontal flip?**  
“Mirror left-right. A flipped car is still a car. Notebook 02 uses `RandomFlip("horizontal")`.”

**Rotation?**  
“Turn the crop by up to 15 degrees. Fill uses nearest pixels.”

**Brightness and contrast?**  
“Make the crop lighter, darker, flatter, or punchier by up to 20%. Helps with lighting changes.”

**Zoom?**  
“Random zoom of 0.15. The object looks closer or farther.”

**Translation?**  
“Shift the crop by up to 5% in x and y.”

**Colour jitter?**  
“Random saturation 0.7–1.3 and hue ±0.05, then clip back to 0–255.”

**What is mosaic?**  
“YOLO training stitches four images into one. `close_mosaic=10` turns mosaic off for the last 10 epochs so the net finishes on normal images.”

**What is MixUp?**  
“Blend two images and their labels. YOLO training sets `mixup=0.1`. CNN MixUp is not in the submitted classification recipe.”

**What is TTA?**  
“Test-time augmentation: predict on the image and a flipped copy, then combine. EfficientNet JSON records horizontal-flip TTA accuracy 0.816. The app does not run TTA.”

**What is `tf.data`?**  
“TensorFlow’s input pipeline. Notebook 02 decodes JPEGs, shuffles train, applies augmentation, batches, and prefetches.”

---

### E. Neural network basics

**What is a neuron / unit?**  
“A small compute step: weighted sum of inputs, plus bias, then activation.”

**What is a weight?**  
“A learned multiplier. Training changes weights so predictions match labels.”

**What is a bias?**  
“A learned offset added after the weighted sum.”

**What is a layer?**  
“A group of units that transform the data. CNNs stack convolution, pooling, and dense layers.”

**What is a Dense / fully connected layer?**  
“Every input connects to every output. Our CNN heads use Dense + ReLU, then Dense + softmax.”

**What is a forward pass?**  
“Push the image through the layers to get scores. The app only does this.”

**What is a logit?**  
“A raw score before softmax or before the final class decision. Softmax turns 25 logits into probabilities.”

**What is a loss function?**  
“A number for how wrong the prediction is. Training tries to lower it.”

**What is sparse categorical crossentropy?**  
“Classification loss when the label is an integer 0–24. It punishes a low softmax score on the true class. Sparse means we store the class id, not a 25-long one-hot vector.”

**What is a gradient?**  
“How much the loss would change if a weight changed a little.”

**What is backpropagation?**  
“The backward pass. It sends the loss gradient back through every layer so each weight knows how to change.”

**What is an optimizer?**  
“The rule that updates weights from gradients. CNNs use Adam. YOLO uses AdamW.”

**What is Adam?**  
“An optimizer that adapts the step size for each weight. Notebook 02 uses it for all four CNNs.”

**What is AdamW?**  
“Adam plus decoupled weight decay. YOLO notebook 03 sets `optimizer="AdamW"`.”

**What is weight decay?**  
“A small penalty on large weights. It is a form of regularization. AdamW applies it.”

**What is a learning rate?**  
“How big each update is. CNN stage 1 uses `1e-3` or `1e-4`. Stage 2 uses `1e-5`. YOLO uses `lr0=0.0003`.”

**What is `lrf`?**  
“YOLO’s final learning-rate fraction. Notebook 03 sets `lrf=0.01`, so the LR ends near 1% of `lr0`.”

**What is ReduceLROnPlateau?**  
“If val loss stops improving for 3 epochs, multiply the CNN learning rate by 0.5, down to `1e-7`.”

**What is an epoch?**  
“One full pass over the training set.”

**What is a batch?**  
“A small group of images in one update. CNN batch is 16 in notebook 02. YOLO batch is 8.”

**What is an iteration / step?**  
“One batch update. Many steps make one epoch.”

**What is a GPU / T4?**  
“A graphics processor that trains nets quickly. Notebooks 02 and 03 are written for a Colab T4.”

**What is float32?**  
“32-bit floating point. Notebook 02 pins `mixed_precision` to float32 for every CNN.”

**What is mixed precision?**  
“Train some ops in 16-bit to save memory. The brief mentioned it for EfficientNet. The submitted notebook forces float32 because mixed precision is easy to get wrong with softmax.”

**What is a checkpoint?**  
“A saved weight file. `ModelCheckpoint` keeps the epoch with the best `val_accuracy`.”

**What is inference?**  
“Run a trained model on a new image. The Streamlit app is inference only.”

**What is training vs inference mode?**  
“Dropout and some BatchNorm behaviour differ. Keras uses `training=False` at predict time. Saved backbones are also called with `training=False` in the builders.”

---

### F. Activation functions

**What is an activation function?**  
“A non-linear function after a layer. Without it, stacked layers act like one linear map and cannot learn shapes, textures, or object parts.”

**What is ReLU?**  
“Rectified Linear Unit: `max(0, x)`. Negatives become 0. Positives pass through. CNN heads use ReLU on the Dense layer.”

**Where is ReLU in this project?**  
“VGG Dense 256, ResNet Dense 256, MobileNet Dense 128, EfficientNet Dense 256, all with `activation="relu"`.”

**Why ReLU in hidden layers?**  
“It is cheap, and gradients stay healthy for positive values. Deep nets train faster than with sigmoid.”

**What is softmax?**  
“The last classification activation. It turns 25 scores into positive numbers that sum to 1. The largest is top-1.”

**What is sigmoid?**  
“Squashes one score to 0–1. It fits yes/no or independent labels. Our crop task is one-of-25, so the output is softmax.”

**ReLU vs softmax here?**  
“ReLU sits inside the head. Softmax sits only at the end and picks one class.”

**What activation does YOLO use inside?**  
“YOLOv8 hidden layers use SiLU, a smooth ReLU-like curve. We did not change that. The detect head outputs box values and 25 class scores per candidate.”

**What is SiLU?**  
“Sigmoid Linear Unit: `x * sigmoid(x)`. It is smooth around zero. Ultralytics YOLOv8 uses it by default.”

**Softmax vs YOLO class scores?**  
“Classification softmax is one 25-vector for the whole crop. YOLO scores each candidate box. The ONNX path takes the max class score, then NMS.”

---

### G. Dropout, BatchNorm, and other regularization

**What is regularization?**  
“Any method that helps the model work on new images, not only the training set.”

**What is overfitting?**  
“The model memorizes training images and does worse on new ones. Train score high, val score lower.”

**What is underfitting?**  
“The model is too weak or not trained enough. Train and val scores both stay low.”

**What is dropout?**  
“During training, dropout randomly turns off a fraction of units in that layer. The net cannot rely on one path. At inference, dropout is off and every unit is used.”

**What dropout rates did we use?**  
“VGG16: 0.5. ResNet50: 0.4. MobileNetV2: 0.3. EfficientNetB0 in notebook 02: two Dropout 0.4 layers. `src/models.py` EfficientNet builder uses one Dropout 0.4. Quote the notebook for the submitted run.”

**Why those dropout rates?**  
“VGG’s Flatten + Dense 256 is large, so dropout is 0.5. MobileNet’s head is smaller, so 0.3 is enough.”

**Is dropout on in the demo?**  
“No. The app only runs inference, so dropout is off.”

**What is Batch Normalization?**  
“It rescales a layer’s outputs using batch mean and variance, then learned scale and shift. Training becomes stabler.”

**Where is BatchNorm in this project?**  
“ResNet, MobileNet, and EfficientNet backbones contain BatchNorm. The submitted EfficientNet head also adds BatchNorm before and after Dense 256. VGG16 has no BatchNorm.”

**Why freeze BatchNorm in stage 2?**  
“Small batches would rewrite pretrained running statistics. Notebook 02 freezes BN on ResNet, MobileNet, and EfficientNet. VGG uses `freeze_bn=False` because it has no BN.”

**What is early stopping?**  
“Stop when val accuracy stops improving, then restore the best weights. Stage 1 patience is 5, EfficientNet stage 1 is 4, stage 2 is 8. YOLO patience is 15.”

**What is ModelCheckpoint?**  
“Save the model only when `val_accuracy` improves.”

**Why not unfreeze the full EfficientNet?**  
“Notebook 02 prints that a full unfreeze overfits this small set. Stage 2 opens the last 80 layers only.”

**What is catastrophic forgetting?**  
“A high learning rate can wipe pretrained features. Stage-2 CNN LR is `1e-5`. YOLO uses freeze-10 and `lr0=0.0003` for the same reason.”

---

### H. CNN building blocks

**What is a CNN?**  
“Convolutional Neural Network. It learns filters for edges, textures, and parts, then predicts a class.”

**Why CNN rather than a plain dense net?**  
“An image is a 2D grid. Convolution keeps that layout and reuses one filter across the image. A dense net on raw pixels would need far more weights.”

**What is a convolution?**  
“A small kernel slides over the input and writes a feature map. Early layers see edges. Later layers see parts.”

**What is a kernel / filter?**  
“The small weight grid used in a convolution, often 3×3.”

**What is a feature map?**  
“The image-shaped output of a convolution. Each channel is one learned pattern.”

**What is stride?**  
“How far the kernel moves each step. Stride 2 shrinks the map.”

**What is padding in a convolution?**  
“Extra border pixels so the kernel can cover the edges. This is separate from `PAD_FRAC` box padding.”

**What is pooling?**  
“Downsampling that keeps a strong value in a small window, often max pooling. The map gets smaller.”

**What is a receptive field?**  
“The input region that one deep unit can see. Deeper layers see larger parts of the object.”

**What is translation tolerance?**  
“A CNN can still recognise an object if it moves a little, because the same filter is reused across the image.”

**What is Flatten?**  
“Unroll the last feature map into one long vector. VGG16 uses Flatten before Dense 256.”

**What is Global Average Pooling?**  
“Average each channel of the last feature map into one number. ResNet, MobileNet, and EfficientNet use `GlobalAveragePooling2D`. The head stays small.”

**What is `include_top=False`?**  
“Load the ImageNet backbone without its original 1000-class classifier. We attach our own 25-class head.”

**What is a backbone?**  
“The convolutional feature extractor.”

**What is a head?**  
“The layers that turn features into the task output: 25-way softmax, or YOLO’s detect layers.”

---

### I. The four CNN architectures

**What is VGG16?**  
“A deep stack of 3×3 convolutions and pooling, 16 weight layers. Simple and large. Our file is about 254 MB. Head: Flatten → Dense 256 ReLU → Dropout 0.5 → softmax.”

**What is ResNet50?**  
“A 50-layer residual network. Skip connections add a block’s input to its output, so deep nets train without vanishing gradients. Head: GAP → Dense 256 → Dropout 0.4 → softmax.”

**What is a residual / skip connection?**  
“A shortcut that adds the input of a block to its output. The block learns a residual change. That is ResNet’s main idea.”

**What is a vanishing gradient?**  
“In a very deep net, early-layer gradients can shrink toward zero, so those layers barely learn. Residuals help.”

**What is MobileNetV2?**  
“A light CNN for phones. It uses depthwise separable convolutions and inverted residuals. Our file is about 28 MB. Head: GAP → Dense 128 → Dropout 0.3 → softmax.”

**What is a depthwise separable convolution?**  
“Split a normal convolution into a per-channel filter, then a 1×1 mix across channels. Fewer weights, faster inference.”

**What is an inverted residual?**  
“MobileNetV2’s block: expand channels, depthwise conv, then project back, with a skip when shapes match.”

**What is EfficientNetB0?**  
“A CNN scaled in depth, width, and input resolution together. B0 is the smallest EfficientNet. Submitted test accuracy is 80.7% on 750 crops. Head uses GAP, BatchNorm, Dense 256, Dropout 0.4, softmax.”

**What is compound scaling?**  
“Grow depth, width, and resolution with one factor. EfficientNet’s design rule.”

**What is MBConv?**  
“EfficientNet’s mobile inverted bottleneck block, with squeeze-and-excitation.”

**What is squeeze-and-excitation?**  
“A small gate that reweights channels so useful feature maps count more.”

**Why four CNNs?**  
“The brief asked for VGG16, ResNet50, MobileNetV2, and EfficientNetB0 so we can compare accuracy, size, and speed.”

**Which CNN is the submitted best?**  
“EfficientNetB0, stored as `best_classification_model`. Its test set has 750 images. The other three CNNs are recorded on 375 images.”

---

### J. Transfer learning and fine-tuning

**What is transfer learning?**  
“Start from weights trained on a large set, then adapt to our 25 classes. CNNs start from ImageNet. YOLO starts from COCO.”

**What is ImageNet pretraining?**  
“The CNN already learned general visual features from 1000 classes. We replace that top with a 25-way head.”

**What is feature extraction?**  
“Freeze the backbone and train only the new head. Stage 1 for VGG, MobileNet, and EfficientNet does this.”

**What is fine-tuning?**  
“Unfreeze some later backbone layers and train them slowly so features adapt to our crops.”

**What is two-stage training?**  
“Stage 1: train the head. Stage 2: unfreeze last blocks at Adam `1e-5`. Notebook 02 uses this for all four CNNs.”

**What did we unfreeze?**  
“VGG last 8 layers. ResNet last 20 in stage 1, then last 40. MobileNet last 40. EfficientNet last 80.”

**Why freeze early layers?**  
“Early layers already detect edges and textures. Later layers are more task-specific. Freezing early layers also saves compute and reduces overfitting.”

**Why not train from scratch?**  
“About 200 images per class is small for a deep net. ImageNet and COCO weights already know everyday objects.”

**What is `weights="imagenet"`?**  
“Keras loads the public ImageNet checkpoint for that backbone.”

---

### K. YOLO and object detection

**What is YOLO?**  
“You Only Look Once. A one-stage detector: one forward pass predicts boxes and classes for the whole image.”

**What is a one-stage detector?**  
“It predicts boxes and classes together. A two-stage detector first proposes regions, then classifies them. YOLO is one-stage, so it is fast.”

**What is YOLOv8m?**  
“Ultralytics medium YOLOv8. The submitted detector. This repo has no recorded comparison of n/s/l/x sizes.”

**What is Ultralytics?**  
“The Python library that trains and runs YOLOv8. Local detection uses `yolov8_best.pt`.”

**What is PyTorch here?**  
“YOLOv8 is a PyTorch model. TensorFlow/Keras runs the four CNNs.”

**What is the YOLO backbone, neck, and head?**  
“Backbone extracts features. Neck mixes features from several scales so small and large objects both work. Head predicts boxes and class scores.”

**What is a feature pyramid / multi-scale detection?**  
“Detect on several feature-map sizes. Small maps see large objects. Large maps see small objects.”

**What is anchor-free detection?**  
“YOLOv8 predicts boxes from feature-map points without a fixed list of anchor shapes.”

**What is `pretrained=True`?**  
“Start YOLO from COCO weights in `yolov8m.pt`.”

**What is `freeze=10`?**  
“Keep the first 10 YOLO modules frozen. Later layers and the 25-class head adapt. Notebook 03 says a high LR on the full net erases COCO features.”

**What did we fine-tune in YOLO?**  
“We started from COCO-pretrained YOLOv8m, froze 10 modules, and trained the rest on our 25-class folder: 40 epochs, batch 8, image size 640, AdamW, `lr0=0.0003`.”

**What is YOLO image size 640?**  
“The detector resizes the scene to 640×640. Classification CNNs use 224.”

**What is a confidence threshold?**  
“Drop boxes whose score is below the cutoff. App default is 0.50. The slider goes from 0.10 to 0.90.”

**What is IoU?**  
“Intersection over Union: overlap area divided by union area, from 0 to 1. mAP@0.5 needs IoU at least 0.5 and the same class.”

**What is NMS?**  
“Non-Maximum Suppression. Keep the highest-score box, drop other same-class boxes with IoU above 0.45.”

**What is objectness / box confidence?**  
“How sure YOLO is that a box contains an object of that class. The table shows this as confidence.”

**What is multi-object detection?**  
“One scene can contain several of the 25 classes. YOLO can return many boxes.”

**What is occlusion?**  
“One object hides part of another. Detection and classification both get harder.”

**What is CNN verify?**  
“Crop each YOLO box and classify it with the best CNN. The UI shows agree or disagree. Boxes stay where YOLO put them. Verify is not part of mAP.”

**What is post-processing?**  
“After the raw YOLO output: confidence filter, NMS, clip boxes to the image, then draw labels.”

**What does the ONNX detector do?**  
“Letterbox to 640, divide by 255, run ONNX Runtime, decode boxes, map them back to the original photo, then per-class NMS in Python.”

---

### L. Evaluation metrics

**What is accuracy?**  
“Fraction of test crops whose top-1 class is correct. EfficientNet: 80.7% on 750 crops.”

**What is top-1?**  
“The class with the highest softmax score. That is the app’s answer.”

**What is top-5?**  
“The true class is among the five highest scores. EfficientNet top-5 was not recorded.”

**What is precision?**  
“Of the items predicted as a class, how many were right.”

**What is recall?**  
“Of the true items of a class, how many we found.”

**What is F1?**  
“Harmonic mean of precision and recall. It is high only when both are high.”

**What is macro average?**  
“Compute the metric per class, then average the 25 values equally. Macro F1 is the classification summary next to accuracy.”

**What is support?**  
“How many test images a class has. EfficientNet support is 30 per class.”

**What is a confusion matrix?**  
“A 25×25 table: rows are true classes, columns are predicted classes. Off-diagonal cells are mistakes. Files: `reports/figures/cm_*.png`.”

**What is a classification report?**  
“scikit-learn’s per-class precision, recall, F1, and support.”

**What is mAP@0.5?**  
“Mean Average Precision over 25 classes at IoU 0.5. YOLO val 0.763, test 0.758. This is a detection metric.”

**What is average precision (AP)?**  
“Area under one class’s precision-recall curve. mAP is the mean of the 25 APs.”

**What is mAP@0.5:0.95?**  
“Average mAP over IoU thresholds from 0.5 to 0.95. Ours is about 0.57, so boxes are often roughly right and less often tight.”

**What is YOLO precision and recall?**  
“Val P 0.782, R 0.660. Test P 0.726, R 0.669. These count detections, not crop accuracy.”

**What is FPS?**  
“Frames per second. JSON stores 30.59 for YOLO. The file does not name the hardware.”

**What is inference time?**  
“Milliseconds per image stored at eval. Do not treat those numbers as this laptop’s speed.”

**What is model size?**  
“Weight-file megabytes. MobileNet about 28 MB, EfficientNet about 41 MB, ResNet about 173 MB, VGG about 254 MB.”

**What is a learning curve?**  
“Train and val accuracy or loss vs epoch. Notebook 02 saves `*_history.png`.”

**Home page YOLO number?**  
“The Home mAP is validation 0.763. Test mAP is 0.758.”

---

### M. Export, deployment, and the app

**What is a `.keras` file?**  
“The saved TensorFlow model: graph plus weights. Local classification loads these four files.”

**What is TensorFlow / Keras?**  
“The deep-learning library used to train and run the CNNs.”

**What is TFLite?**  
“TensorFlow Lite: a smaller exported graph for devices and light servers. Cloud classification uses `best_cnn_dynamic.tflite`.”

**What is dynamic-range quantization?**  
“TFLite `Optimize.DEFAULT`. Weights are stored more compactly. Notebook 04 writes `best_cnn_dynamic.tflite` at about 24.5 MB.”

**What is ONNX?**  
“Open Neural Network Exchange: a portable model file. Cloud detection uses `yolov8_best.onnx`.”

**What is ONNX Runtime?**  
“The engine that runs the ONNX YOLO file on CPU.”

**What is LiteRT?**  
“The runtime the cloud app uses to run the TFLite classifier (`ai-edge-litert`).”

**What is Git LFS?**  
“Git Large File Storage. Weight files are large, so git stores pointers unless you `git lfs pull`.”

**What is Streamlit?**  
“A Python library that turns scripts into a web app. `app.py` uses `st.navigation` for Home, Classification, Detection, Performance, and About.”

**What is model caching?**  
“`@lru_cache` keeps loaded models in memory so the second prediction does not reload the file.”

**What is Streamlit Community Cloud?**  
“The intended free host. Free Cloud Python cannot install TensorFlow or PyTorch, so the hosted demo is TFLite plus ONNX.”

**What is Hugging Face in this project?**  
“We stream the COCO subset from Hugging Face Datasets. The brief also mentioned Spaces for hosting.”

**What is a confidence slider?**  
“The detection page control. It changes which boxes are kept. IoU stays 0.45 in code.”

**What does the Performance page do?**  
“It reads `reports/metrics.json` and figure PNGs. It does not re-run the test set.”

---

### N. Tools named in the brief

**Python?**  
“The language of the notebooks, `src/`, and the Streamlit app.”

**pandas?**  
“Tables. Metrics pages and notebooks use it for scores and EDA tables.”

**NumPy?**  
“Arrays. Images become float arrays before the model. Local TensorFlow needs `numpy<2.6`.”

**scikit-learn?**  
“Metrics: accuracy, precision, recall, F1, confusion matrix, classification report.”

**matplotlib / seaborn / Altair?**  
“Plots. Notebooks draw EDA, histories, and confusion matrices. The Performance page draws Altair bars.”

**Google Colab?**  
“The training environment. Dataset notebook can run on CPU. CNN and YOLO notebooks expect a T4 GPU.”

---

### O. One-line memory card

```
ReLU in the head, softmax at the end
Dropout 0.5 / 0.4 / 0.3 / 0.4, off at demo
CNN = conv + pooling + head; 224 crop
VGG Flatten; others GAP
ImageNet → 25-class head → last-block fine-tune 1e-5
YOLO = boxes + classes; freeze 10; 640; NMS IoU 0.45
Accuracy = crops; mAP = boxes
Train / val / test; seed 42; letterbox training crops
Cloud = TFLite + ONNX
```
