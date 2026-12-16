# Pneumonia Detection from Chest X-Rays using CNN 🩺

A Deep Learning project for binary classification of chest X-ray images (**Normal** vs. **Pneumonia**) using Convolutional Neural Networks (CNN) in TensorFlow/Keras.

## 📌 Project Overview
- **Dataset:** `PneumoniaMNIST` (MedMNIST repository) — `64×64` grayscale chest X-ray scans (`4,708` training, `524` validation, and `624` test images).
- **Preprocessing:** Reshaped images to `(64, 64, 1)` and normalized pixel intensities to `[0, 1]`.

## 🧠 Model Architectures & Results
1. **Base CNN (`med_cnn`):**
   - 3 Convolutional blocks (`32`, `64`, `128` filters of size `3×3`) + `MaxPooling2D` + `Dropout(0.4)` + `Sigmoid` output.
   - **Test Accuracy:** `86.70%` (`1,141,505` parameters)
2. **VGG-Style CNN (`vgg_cnn`):**
   - Stacked double `3×3` `Conv2D` layers with `BatchNormalization` per block.
   - **Test Accuracy:** `73.72%` (`1,336,161` parameters) — demonstrated faster overfitting on a small dataset due to higher model capacity.

## 📂 Repository Contents
- `Hossein_Seif_Pneumonia_CNN.ipynb`: Full Google Colab notebook with training curves and inference on unseen test samples.
- `pneumonia_cnn_report.pdf`: Detailed technical report and architectural analysis.

## 🛠️ Tech Stack
`Python` • `TensorFlow / Keras` • `NumPy` • `Matplotlib` • `MedMNIST`
