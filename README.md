# 🌿 CropGuard: Multi-Crop Disease Detection & Explainable AI (XAI)

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Torchvision](https://img.shields.io/badge/Torchvision-0.15%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Model](https://img.shields.io/badge/Backbone-ConvNeXt--Tiny-10b981)](https://arxiv.org/abs/2201.03545)
[![XAI](https://img.shields.io/badge/Explainability-Grad--CAM-059669)](https://arxiv.org/abs/1610.02391)
[![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-96.02%25-brightgreen)](#-performance-benchmarks)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 📌 Table of Contents
- [Executive Overview](#-executive-overview)
- [System Architecture](#-system-architecture)
- [Supported Crops & Classes (22 Categories)](#-supported-crops--classes-22-categories)
- [Key Features](#-key-features)
- [Performance Benchmarks](#-performance-benchmarks)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Training the Model](#-training-the-model)
- [Running the Interactive Web App](#-running-the-interactive-web-app)
- [Explainable AI (Grad-CAM) & Severity Index](#-explainable-ai-grad-cam--severity-index)
- [Authors & Acknowledgments](#-authors--acknowledgments)

---

## 📖 Executive Overview

CropGuard is an end-to-end agricultural deep learning system engineered to address the critical **"Expert Gap"** in crop pathology diagnosis. Traditional visual inspection of foliar pathogens is subjective, labor-intensive, and prone to misdiagnosis between visually resembling bacterial, fungal, and viral infections. 

CropGuard replaces traditional CNN architectures with a fine-tuned **ConvNeXt-Tiny** backbone, utilizing modern 7×7 depthwise convolutions and inverted bottleneck layers to achieve state-of-the-art multi-crop classification across **22 distinct health states** in **Cashew, Cassava, Maize, and Tomato**.

To eliminate the traditional "black-box" barrier of AI in agriculture, CropGuard integrates **Stage-4 Grad-CAM (Gradient-weighted Class Activation Mapping)** to generate localized activation heatmaps on infected foliage, mathematically estimates **lesion severity percentages**, and dispenses structured **agronomic action protocols** (emergency, organic, chemical, and preventive).

---

## 🏗️ System Architecture

```mermaid
graph LR
    A[Input Leaf: Upload / Gallery / Camera] --> B[Image Preprocessing & Normalization]
    B --> C[ConvNeXt-Tiny Feature Backbone]
    C --> D[Multi-Class Classifier Head - 22 Classes]
    D --> E[Predicted Crop & Condition + Confidence %]
    C --> F[Grad-CAM Hook Stage-4]
    F --> G[Lesion Heatmap & Severity Level]
    E --> H[Agronomic Prescription Engine]
    G --> I[Earthy-Industrial Streamlit Dashboard]
    H --> I
    E --> I
```

---

## 🎯 Supported Crops & Classes (22 Categories)

| Crop | Supported Pathology Conditions |
| :--- | :--- |
| **Cashew** | Anthracnose, Gummosis, Healthy Foliage, Leaf Miner, Red Rust |
| **Cassava** | Bacterial Blight, Brown Spot, Green Mite Damage, Healthy Plant, Mosaic Virus |
| **Maize** | Fall Armyworm Damage, Grasshopper Foliage Damage, Healthy Maize, Leaf Beetle / Flea Beetle, Northern Leaf Blight, Gray Leaf Spot, Streak Virus |
| **Tomato** | Healthy Tomato, Early/Late Leaf Blight Complex, Yellow Leaf Curl Virus (TYLCV), Septoria Leaf Spot, Verticillium Wilt |

---

## 🌟 Key Features

1. **High-Precision ConvNeXt Backbone**:
   - Modern pure-convolutional network with Vision Transformer (ViT) design principles.
   - Pre-trained on ImageNet-1K and fine-tuned with **Label Smoothing Cross-Entropy Loss** ($\epsilon = 0.1$).

2. **Explainable AI (Grad-CAM)**:
   - Visualizes the exact morphological regions (lesions, necrotic chlorosis, pest chewing) that drove the classification.
   - Dynamic alpha-blending slider ($\alpha = 0.1 \to 0.9$) and multiple colormaps (`jet`, `turbo`, `viridis`, `inferno`, `plasma`).

3. **Lesion Severity Indexing**:
   - Computes activation energy and spatial surface ratio of infected regions.
   - Automatically classifies damage into **`HEALTHY (0.0%)`**, **`MILD (<28%)`**, **`MODERATE (28–60%)`**, or **`SEVERE (>60%)`**.

4. **Agronomic Prescription Engine**:
   - Comprehensive treatment database mapping immediate emergency rogueing, organic/bio-fungicide controls (e.g. *Trichoderma*, *Bacillus*, Neem), chemical formulations (with exact active ingredients & dilution rates), and cultural rotation strategies.

5. **Ultra-Modern "Earthy-Industrial" Dashboard**:
   - Built on Streamlit with custom CSS, dark slate backgrounds, glowing emerald status badges, and interactive probability distribution bar charts.
   - Exportable one-click diagnostic `.txt` report generator.

---

## 📊 Performance Benchmarks

| Evaluation Metric | ConvNeXt-Tiny Result |
| :--- | :---: |
| **Best Validation Accuracy** | **`96.02%`** |
| **Held-Out Test Set Accuracy** | **`93.18%`** |
| **Macro Average F1-Score** | **`0.9319`** |
| **Weighted Average F1-Score** | **`0.9319`** |
| **Inference Latency** | **`< 1.0 second`** per image (CPU) |

### 📈 Convergence & Evaluation Plots

- **Training & Validation Curves**: [`accuracy_loss_curve.png`](accuracy_loss_curve.png)
- **22-Class Confusion Matrix**: [`confusion_matrix.png`](confusion_matrix.png)
- **Multi-Class ROC-AUC Curves**: [`roc_curve.png`](roc_curve.png)

---

## 📁 Project Directory Structure

```text
Plant-disease-Detection/
├── dataaset/                         # Agricultural leaf pathology dataset (22 crop classes)
│   ├── Cashew anthracnose/
│   ├── Cashew gumosis/
│   ├── ...
│   └── Tomato verticulium wilt/
├── app.py                            # Streamlit web application with Earthy-Industrial UI
├── model.py                          # ConvNeXt-Tiny architecture, Grad-CAM, and inference pipeline
├── disease_info.py                   # Comprehensive agronomic database & remedy protocols
├── train.py                          # Training & evaluation pipeline (generates logs & charts)
├── crop_disease_model.ipynb          # Interactive Jupyter Notebook pipeline
├── class_names.json                  # Index mapping of the 22 target classes
├── metrics_summary.json              # Detailed classification metrics, precision, recall & F1
├── training_log.json                 # Epoch-by-epoch loss and accuracy metrics
├── accuracy_loss_curve.png           # Accuracy and loss convergence plot
├── confusion_matrix.png              # Multi-class confusion matrix plot
├── roc_curve.png                     # Multi-class ROC curves plot
├── MULTI-CROP DISEASE DETECTION MODEL.pdf # Project design specification & report
└── README.md                         # Detailed project documentation
```

---

## 🚀 Installation & Quickstart

### 1. Clone or Open the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Plant-disease-Detection.git
cd Plant-disease-Detection
```

### 2. Set Up a Python Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install torch torchvision streamlit numpy pandas matplotlib pillow scikit-learn
```

---

## ⚡ Running the Interactive Web Application

To launch the CropGuard diagnostic dashboard:

```bash
streamlit run app.py
```

Then open your browser to **`http://localhost:8501`**.

#### Features inside the UI:
- **Leaf Ingestion**: Upload a photo (`.jpg`, `.jpeg`, `.png`), pick a pre-loaded sample from the dataset gallery, or capture live via camera.
- **View Toggle**: Switch between Grad-CAM Overlay, Original Leaf, Dual Comparison, and Raw Attention Heatmaps.
- **Severity Meter**: View the calculated lesion severity level with visual progress bar.
- **Action Plan**: Review tailored organic, biological, and chemical prescriptions.
- **Top-5 Probabilities**: Inspect probability distributions for alternative candidates.
- **Report Export**: Download diagnostic summary reports for farm records.

---

## 🧪 Training the Model

To train or fine-tune the model on the dataset:

```bash
python train.py
```

### Hyperparameter Configuration in `train.py`:
```python
train_model(
    epochs=5,                # Number of training epochs
    batch_size=16,           # Mini-batch size
    learning_rate=2e-4,      # AdamW learning rate
    samples_per_class=80,    # Samples per class for fast CPU training (or None for all 25,220 images)
    model_save_path="cropguard_model.pth"
)
```

---

## 🔬 Explainable AI (Grad-CAM) & Severity Index

### 1. Grad-CAM Activation Computation
Grad-CAM computes the gradient of class score $y^c$ with respect to feature activation maps $A^k$ in the final convolutional stage of ConvNeXt (`model.features[-1][-1]`):

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{i,j}^k}$$

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

### 2. Severity Index Formula
The composite disease severity index is formulated as:

$$\text{Severity Index} = 0.6 \times \left(\frac{\sum [L > 0.40]}{N}\right) + 0.4 \times \text{Mean}(L_{[L > 0.40]})$$

---

## 👥 Authors & Acknowledgments

- **Priyanka Singh** (24BAI10316)
- **Vipul Kumar Verma** (24BAI10619)
- **Divyanshi Shrivastava** (24BAI10822)
- **Manish Ranjan Rout** (24BAI10633)
- **Thribhuwan Singh** (24BAI10358)
- **P Roshan** (24BAI10682)

**Supervised by:** Dr. Vinesh Kumar (School of Computing Science and Engineering, VIT Bhopal University)
