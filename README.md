
# Iris Flower Classification Using Machine Learning

## Project Overview

This project focuses on classifying Iris flowers into three
different species using Machine Learning algorithms.

The project uses the Iris dataset from Kaggle and implements
three supervised classification algorithms:

1. Logistic Regression (LR)
2. K-Nearest Neighbors (KNN)
3. Decision Tree (DT)

## Dataset Information

Dataset: Iris Flower Dataset

Source: Kaggle

https://www.kaggle.com/datasets/uciml/iris

The dataset contains three flower species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

### Features

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Target variable: Species

## Project Structure

```text
small_dataset/
│
├── data/
│   └── Iris.csv
│
├── outputs/
│   ├── visualizations/
│   └── results/
│
├── venv/
│
├── main.py
├── preprocessing.py
├── modify.py
├── prediction.py
├── requirements.txt
├── README.md
├── .env
└── .gitignore
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- Python-dotenv
- Visual Studio Code

## Project Workflow

1. Dataset Loading
2. Data Cleaning
3. Missing Value Handling
4. Duplicate Removal
5. Exploratory Data Analysis (EDA)
6. Data Visualization
7. Feature Scaling
8. Class Imbalance Checking
9. Train-Test Splitting
10. Model Training
11. Model Evaluation
12. Model Comparison
13. New Flower Prediction

## Data Preprocessing

The following preprocessing techniques are used:

- Removal of duplicate records.
- Handling missing numerical values using median imputation.
- Removal of unnecessary ID columns.
- Conversion of features into numeric format.
- Feature scaling using StandardScaler.
- Train-test splitting using an 80:20 ratio.

## SMOTE

SMOTE (Synthetic Minority Over-sampling Technique) is
checked to handle class imbalance.

The Iris dataset is generally balanced, so SMOTE is
normally not required.

If class imbalance is detected, SMOTE is applied only
to the training data.

## Machine Learning Algorithms

### 1. Logistic Regression

Used to classify Iris flowers into three species.

### 2. K-Nearest Neighbors (KNN)

Uses the five nearest neighbors to classify new flowers.

### 3. Decision Tree

Uses decision rules to classify flower species.

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Model Performance Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 93.33% | 93.33% | 93.33% | 93.33% |
| KNN | 93.33% | 94.44% | 93.33% | 93.27% |
| Decision Tree | 93.33% | 93.33% | 93.33% | 93.33% |

### Best Model

Logistic Regression was selected by the implemented
accuracy-based model selection procedure.

All three models achieved the same accuracy of 93.33%.

KNN achieved the highest precision of 94.44%.

## Prediction

The trained model predicts the species of a new Iris
flower using four input measurements:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The selected model and preprocessing objects are saved
using Joblib.

## Installation and Setup

### Step 1: Clone or Download Project

Download the project and open its folder in VS Code.

### Step 2: Create Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 5: Run Main Project

```bash
python main.py
```

### Step 6: Run Prediction

```bash
python prediction.py
```

## Outputs

The project generates:

- Species distribution graph.
- Feature histograms.
- Boxplots.
- Pairplot.
- Correlation heatmap.
- Confusion matrices.
- Model comparison graph.
- Model performance CSV.
- Saved trained model.

## Conclusion

This project demonstrates an end-to-end Machine Learning
classification workflow using the Iris dataset.

Three supervised learning algorithms were implemented
and compared.

All three models achieved 93.33% accuracy.

Logistic Regression was selected as the best model based
on the project's accuracy-based selection rule.

## Author

Machine Learning Student Project
