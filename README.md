# Pneumonia Detection from Chest X-rays

## Problem Statement
Pneumonia is a lung infection that inflames the air sacs, which may fill with fluid or pus. Chest X-rays are the most common diagnostic tool, but reading them requires an experienced radiologist. This project builds deep learning models that automatically classify a chest X-ray as **NORMAL** or **PNEUMONIA**, and compares a **custom CNN** trained from scratch against a **transfer learning** model using a pretrained **MobileNetV2** backbone.

## Dataset
- **Source:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle (Paul Mooney)
- **Size:** 5,856 chest X-ray images (JPEG)
- **Classes:** 2 - `NORMAL`, `PNEUMONIA`
- **Predefined splits:**

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |

> The training set is imbalanced (about 3 pneumonia images for every normal image). The official validation split is tiny (16 images), so the transfer learning model uses a 20% hold-out of the training set for validation instead.

## Methodology

### 1. Custom CNN (built from scratch)
- Built with Keras/TensorFlow
- Four convolution blocks with increasing filters (32 -> 64 -> 128 -> 192), with Batch Normalization and Max Pooling
- Global Average Pooling, two Dense layers with Dropout (0.40 and 0.20), and a sigmoid output
- Preprocessing: images resized to 224x224 and rescaled to [0, 1]
- Data augmentation (training only): horizontal flip, small rotation, zoom, contrast
- Training: Adam (learning rate 2e-4), binary cross-entropy, batch size 32, up to 18 epochs
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

### 2. Transfer Learning (MobileNetV2)
- Backbone: MobileNetV2 pretrained on ImageNet, convolutional base frozen
- Custom head: Global Average Pooling -> Dense(64) -> Dropout(0.3) -> Dense(1, sigmoid)
- Training: Adam (learning rate 1e-4), binary cross-entropy, up to 14 epochs
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- A further training stage with the top layers of the base model unfrozen was also run

## Evaluation
- Accuracy, precision, recall and loss curves
- Classification report and confusion matrix on the test set (624 images)
- Side-by-side comparison of both models on the same test set

## Results (test set, 624 images)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Custom CNN | **88.94%** | **91.26%** | 91.03% |
| MobileNetV2 (transfer learning) | 76.76% | 73.42% | **98.46%** |
| MobileNetV2 (after extra training stage) | 77.40% | 74.08% | 98.21% |

**Custom CNN - classification report**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| NORMAL | 0.8511 | 0.8547 | 0.8529 | 234 |
| PNEUMONIA | 0.9126 | 0.9103 | 0.9114 | 390 |

**Confusion matrix (Custom CNN):** 200 normal and 355 pneumonia images were classified correctly; 34 normal images were flagged as pneumonia and 35 pneumonia images were missed.

### Observations
- The custom CNN gave the best overall accuracy and a more balanced result across both classes.
- MobileNetV2 caught almost every pneumonia case (recall about 98%) but wrongly flagged many normal X-rays as pneumonia, which lowered its precision and accuracy.
- Both models reach high accuracy on the training data, but test performance is lower, which is typical for this dataset because the test images differ from the training images.

## Repository Structure
```
├── README.md
├── notebooks/
│   └── pneumonia_detection.ipynb   # CNN + transfer learning
└── data/                           # Kaggle dataset (downloaded via Kaggle API, not committed)
```

## How to Run
1. Open `notebooks/pneumonia_detection.ipynb` in Google Colab.
2. Set Runtime -> Change runtime type -> **T4 GPU**.
3. Create your own Kaggle API key (Kaggle -> Settings -> API) and upload `kaggle.json` when asked.
4. Run all cells in order.

## Disclaimer
This is an educational project and is not intended for medical diagnosis.
