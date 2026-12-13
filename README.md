# Student Classroom Behaviour Detection Using YOLOv8

## Project overview

This project implements object detection for five observable classroom behaviours using YOLOv8 Nano and two subsets of the publicly available SCB dataset. The notebook combines the source datasets, remaps their labels into a shared five-class scheme, trains a YOLOv8n model, and evaluates the trained checkpoint on a custom held-out test split.

**Scope:** This project detects visible behaviour categories. It does not yet classify students as engaged or disengaged, and it does not implement context-aware engagement inference.

## Behaviour classes

1. Hand-raising
2. Reading
3. Writing
4. BowHead
5. TurnHead

## Dataset sources and preparation

The notebook downloads two dataset archives from the Hugging Face dataset repository `wintonYF/SCB-Dataset`:

- Bow/Turn Head subset
- Hand-raising/Read/Write subset

It combines images from the source `train` and `val` folders, maps the labels to the five classes above, and creates a new split:

| Split | Proportion |
|---|---:|
| Train | 70% |
| Validation | 20% |
| Test | 10% |

The split is randomized with seed 42. The notebook saves a `split_manifest.csv` file to Google Drive to record the source image and assigned split.

### Evaluation limitation

The filenames observed in the supplied dataset (for example, `0000001.jpg`) do not provide a verified video or session identifier. Consequently, the notebook uses an **image-level random split**. It checks that the same source image is not assigned to more than one split, but it cannot establish that related frames from the same video/session are separated.

## Model and training configuration

- Framework: Ultralytics YOLO
- Model: YOLOv8n (`yolov8n.pt`, pretrained weights)
- Epochs: 50
- Image size: 416 × 416
- Batch size: 8
- Device: CUDA GPU (`device=0`)
- Random seed: 42
- Deterministic training: enabled
- Workers: 2
- Early-stopping patience: 50
- Ultralytics package: pinned to `8.4.160` in the notebook

The notebook automatically selects a new experiment folder in Google Drive (for example, `yolov8n_five_classes`, `yolov8n_five_classes_run2`, and so on) so existing experiment checkpoints are not overwritten.

## How to run

This notebook is designed for **Google Colab**.

1. Open the `.ipynb` file in Google Colab.
2. Select a GPU runtime (for example, T4 GPU) under Runtime settings.
3. Run the notebook cells from top to bottom.
4. Authorize Google Drive access when prompted.
5. The notebook downloads the dataset archives, prepares the combined dataset, trains YOLOv8n, and evaluates the best checkpoint on the custom test split.

Training outputs, checkpoints, plots, the dataset YAML, and the split manifest are saved under:

`MyDrive/SCB_reproduction/`

The notebook uses Google Colab-specific paths and Google Drive mounting; it is not currently configured as a standalone local script.

## Evaluation

After training, the notebook loads the `best.pt` checkpoint from the current run and evaluates it on the `test` split specified in the generated dataset YAML. It reports:

- Precision
- Recall
- mAP@50
- mAP@50–95

## Tools and technologies

- Python
- Google Colab
- Ultralytics YOLOv8
- PyTorch
- Hugging Face Hub
- Computer Vision
- Deep Learning

## Limitations and future work

The current model detects visible behaviour classes, but behaviour detection alone does not determine a student's engagement state. The broader research direction is to investigate context-aware engagement interpretation by combining visual observations with information about classroom activities and what students are expected to do.

Potential next steps include obtaining verified video/session identifiers and conducting group-based evaluation, reporting per-class metrics and confusion-matrix analysis, and evaluating context-aware methods separately from behaviour detection.

## Reproducibility notes

The notebook pins the Ultralytics version and fixes the random seed. Exact results may still vary with the dataset version, runtime, hardware, and library dependencies. The split manifest records the generated image-level assignments. The notebook's outputs are cleared in this GitHub-ready copy; run it in Colab to generate fresh outputs.
