[README (2).md](https://github.com/user-attachments/files/30357388/README.2.md)
# Breast Cancer Classification using K-Nearest Neighbors (KNN)

**Name:** Priyanshu Raman
**Registration Number:** 23BCY10031

## Overview

This project builds a K-Nearest Neighbors (KNN) classifier to predict whether a breast tumor is **malignant (M)** or **benign (B)** based on diagnostic measurements derived from digitized images of fine needle aspirate (FNA) of breast masses. The dataset used is the [Breast Cancer Wisconsin (Diagnostic) Data Set](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) from Kaggle.

## Project Structure

```
.
├── knn_breast_cancer_classification.py   # Main script
├── data.csv                               # Dataset (not included, see Setup)
├── .gitignore
└── README.md
```

## Workflow

The script is organized into five tasks:

1. **Data Understanding** — Loads the dataset, previews records, identifies the target variable (`diagnosis`) and numerical features, and prints dataset info and summary statistics.
2. **Data Preprocessing** — Checks for missing values, drops unnecessary columns (`id`, `Unnamed: 32`), encodes the target variable (M → 1, B → 0), splits the data into 80% training / 20% testing, and standardizes feature values using `StandardScaler`.
3. **Model Development** — Trains a `KNeighborsClassifier` with K = 5 and generates predictions on the test set.
4. **Model Evaluation** — Computes accuracy, precision, recall, and F1-score, and prints a confusion matrix along with key observations.
5. **Conclusion** — Summarizes findings, the importance of feature scaling for distance-based models, and a known limitation of KNN (its cost at prediction time as a lazy learner).

## Setup

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install pandas numpy scikit-learn
```

### 3. Add the dataset
Download `data.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) and place it in the project's root directory (same folder as the script). The dataset is not tracked in this repository (see `.gitignore`).

### 4. Run the script
```bash
python knn_breast_cancer_classification.py
```

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn

## Notes

- Feature scaling is essential here since KNN relies on Euclidean distance, and unscaled features with larger ranges would dominate the distance calculation.
- KNN is a lazy learner: it stores the training data and does all its computation at prediction time, which can make it slow on large datasets.
