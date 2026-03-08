# Multi-Label Image Classification & CNN Architecture Optimization 

[![Dataset: Pascal VOC 2012](https://img.shields.io/badge/Dataset-Pascal%20VOC%202012-blue)](#)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c)](#)
[![Task: Multi-Label Classification](https://img.shields.io/badge/Task-Multi--Label%20Classification-brightgreen)](#)

> **Collaborative Project:** This repository contains collaborative research and implementation developed alongside Fabio Susin, Pau Roca, Rubent Catalan, Segrio Martinez and me, during the MSc in Artificial Intelligence at UPC.

## Project Overview
The objective of this project is to design, train, and aggressively optimize Convolutional Neural Networks (CNNs) for multi-label image classification using the **Pascal VOC 2012** dataset. 

Rather than simply training a single network, this project serves as a comprehensive ablation study to maximize the **Mean Average Precision (mAP)** while analyzing the inherent trade-offs between model accuracy, computational efficiency (GPU-hours / inference time), and memory footprint.

## Key Experimental Phases

### 1. Exploratory Data Analysis (EDA) & Label Distribution
Before modeling, we performed a thorough statistical analysis of the dataset to address potential bottlenecks:
* Object-level and image-level frequency counting.
* Analysis of area ratios (object area vs. image area) using bounding box metadata to understand the distribution of object sizes and identify potential challenges with small objects.

### 2. Baseline Modeling
* **Architecture:** Pretrained ResNet-18 (ImageNet).
* **Setup:** Custom PyTorch dataloaders encoding multi-hot vectors.
* **Optimization:** Adam optimizer paired with `BCEWithLogitsLoss`.
* **Augmentation:** Minimal (Resize + Normalization) to establish a solid baseline.

### 3. Architecture Benchmarking
We conducted a comparative study to understand accuracy vs. efficiency trade-offs across different model families:
* **Models Evaluated:** ResNet-18, ResNet-50, MobileNetV3-Large, EfficientNet-B0.
* **Key Insights:** Analyzed whether deeper models consistently yield better results, evaluated mAP per GPU-hour, and identified architectures robust against overfitting and capable of detecting small objects.

### 4. Advanced Transfer Learning Strategies
To optimize convergence speed and mitigate overfitting, we benchmarked several training paradigms:
* Training from scratch vs. Freezing the pretrained backbone.
* Gradual unfreezing of layers.
* Implementation of **Discriminative Learning Rates** (layer-specific LRs).
* Learning rate scheduling (Warm-up vs. No Warm-up).

### 5. Data Augmentation & Loss Optimization
To combat dataset imbalance and improve per-class Average Precision (AP):
* **Augmentation Pipeline:** Horizontal flip, Color Jitter, Random Resized Crop, MixUp, and CutMix.
* **Loss Functions:** Transitioned from standard BCE to **Weighted BCE** and **Focal Loss** to handle class frequency disparities.
* **Classification Head:** Compared Linear heads vs. 2-layer MLPs with Dropout regularization.

### 6. Performance Tuning (Bonus)
* Extensive hyperparameter tuning (Learning Rate and Batch Size).
* **Mixed Precision Training** (AMP) for accelerated computation and reduced memory usage.
* Tuning of per-class probability thresholds to maximize the final F1/mAP scores.

## Evaluation Metrics
* **Primary:** Mean Average Precision (mAP) following standard VOC-style evaluation.
* **Secondary:** Per-class AP, Confusion Matrix, Inference time (ms/image), and Model size (MB).

## 🛠️ Tech Stack
* **Deep Learning:** PyTorch, Torchvision
* **Optimization:** AMP (Automatic Mixed Precision), Focal Loss
* **Data Handling:** NumPy, Pandas, OpenCV / Scikit-Image

---
*Developed as part of the Advanced Computer Vision coursework for the Master in Artificial Intelligence at Universitat Politècnica de Catalunya (UPC).*