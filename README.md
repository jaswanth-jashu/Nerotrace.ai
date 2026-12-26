# 🧠 NeuroTrace AI
### Evidence-Driven Brain MRI Review Assistant

**NeuroTrace AI** is an experimental AI-powered Brain MRI Review Assistant designed to classify brain MRI images into four dataset categories and provide explainability support through Grad-CAM visualizations.

The project combines Deep Learning, Computer Vision, and Explainable AI to support structured MRI image review and human oversight.

---

## 🚀 Key Features

- **MRI Image Classification:** Classifies brain MRI images into four categories.
- **Deep Learning Model:** Uses a ResNet18 architecture with transfer learning.
- **Explainable AI:** Generates Grad-CAM visualizations to illustrate image regions influencing model predictions.
- **Model Evaluation:** Provides accuracy, precision, recall, F1-score, and confusion matrix.
- **AI-Generated Summaries:** Produces structured educational summaries based on model predictions and scores.
- **Interactive Dashboard:** Streamlit-based interface for image analysis and review.

## 🧠 Classification Categories

| Category | Description |
|---|---|
| Glioma | Dataset category for glioma images |
| Meningioma | Dataset category for meningioma images |
| No Tumor | Dataset category labelled as no tumor |
| Pituitary | Dataset category for pituitary tumor images |

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning |
| Torchvision | ResNet18 and image transformations |
| OpenCV | Image processing and Grad-CAM visualization |
| Streamlit | Interactive web application |
| Scikit-learn | Model evaluation |
| NumPy & Pandas | Data processing |
| Matplotlib | Visualization |

## 🏗️ Project Architecture

```text
NeuroTrace-AI/
│
├── ai_engine/
│   ├── preprocessing/
│   │   └── mri_dataset.py
│   ├── models/
│   │   └── mri_classifier.py
│   ├── evaluation/
│   │   └── evaluate_classifier.py
│   ├── explainability/
│   │   └── gradcam.py
│   └── reporting/
│       └── summary_generator.py
│
├── reports/
│   ├── evaluation/
│   │   ├── classification_report.csv
│   │   └── confusion_matrix.csv
│   └── gradcam/
│
├── scripts/
│   ├── create_dataset_split.py
│   ├── dataset_audit.py
│   ├── duplicate_check.py
│   └── verify_dataset_split.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Model Performance

The current ResNet18 model was evaluated on a held-out test set.

| Evaluation Metric | Result |
|---|---:|
| Test Images | 858 |
| Test Accuracy | 90.09% |
| Macro F1-score | 0.90 |
| Weighted F1-score | 0.90 |

**Class-wise F1-score**

| Class | F1-score |
|---|---:|
| Glioma | 0.91 |
| Meningioma | 0.80 |
| No Tumor | 0.95 |
| Pituitary | 0.92 |

*Note: These are preliminary experimental results. Patient-level separation has not been verified, so the metrics do not establish generalization to unseen patients or clinical performance.*

## 🔍 Explainable AI — Grad-CAM

NeuroTrace AI uses Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize image regions that influence the model's predicted category.

Grad-CAM is an explanation of model influence, not proof of a tumor's location or a validated tumor segmentation.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/jaswanth-jashu/Nerotrace.ai.git
```

### 2. Navigate to the project directory

```bash
cd Nerotrace.ai
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the dataset

The MRI dataset is not included in this repository.

Obtain the dataset separately and place the `Training` directory in the project root, maintaining the following folder structure:

```text
Training/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/
```

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 🔬 Research and Development

NeuroTrace AI is being developed with a focus on:

- Explainable medical image classification.
- Evidence-oriented model evaluation.
- Transparent prediction scores.
- Human-in-the-loop review.
- Responsible AI in medical imaging.

## ⚠️ Disclaimer

NeuroTrace AI is an experimental research and educational prototype. It is not clinically validated, is not a medical device, and must not be used for autonomous diagnosis or treatment decisions.

Model predictions and Grad-CAM visualizations are not medical conclusions. All outputs require review by qualified healthcare professionals.

## 👨‍💻 Developer

**Jaswanth Sai Varma**

B.Tech — Computer Science and Engineering (Artificial Intelligence & Machine Learning)

GitHub: [@jaswanth-jashu](https://github.com/jaswanth-jashu)

---

⭐ If you find this project interesting, consider giving the repository a star!
