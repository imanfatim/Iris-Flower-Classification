
# =====================================================
# IRIS FLOWER CLASSIFICATION - COMPLETE ML PROJECT
# LR + KNN + DECISION TREE
# =====================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# =====================================================
# 1. CREATE OUTPUT FOLDERS
# =====================================================

os.makedirs("outputs/visualizations", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

sns.set_theme(style="whitegrid")

# =====================================================
# 2. LOAD DATASET
# =====================================================
import os
from dotenv import load_dotenv

load_dotenv()

DATA_PATH = os.getenv(
    "DATA_PATH",
    "data/Iris.csv"
)

print(DATA_PATH)
#print("\n========== DATA LOADING ==========")

df = pd.read_csv("Iris.csv")

# Standardize column names
df.columns = df.columns.str.strip()

print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
df.info()

# Find target column
target_col = next(
    (col for col in df.columns
     if col.lower() == "species"),
    None
)

if target_col is None:
    raise ValueError("Species column not found in CSV!")

# Remove unnecessary ID column
id_cols = [
    col for col in df.columns
    if col.lower() in ["id", "unnamed: 0"]
]

df.drop(columns=id_cols, inplace=True)

# =====================================================
# 3. DATA CLEANING
# =====================================================

print("\n========== DATA CLEANING ==========")

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Clean target values
df[target_col] = df[target_col].astype("string").str.strip()

# Remove rows with missing target
df.dropna(subset=[target_col], inplace=True)

# Convert feature columns into numeric
feature_cols = [
    col for col in df.columns
    if col != target_col
]

for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Replace infinite values with NaN
df[feature_cols] = df[feature_cols].replace(
    [np.inf, -np.inf], np.nan
)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)

# =====================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================

print("\n========== DATA ANALYSIS ==========")

print("\nStatistical Summary:")
print(df.describe())

print("\nSpecies Distribution:")
print(df[target_col].value_counts())

# Class distribution visualization
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x=target_col)
plt.title("Iris Species Distribution")
plt.tight_layout()
plt.savefig("outputs/visualizations/class_distribution.png")
plt.show()

# Histograms
df[feature_cols].hist(
    figsize=(10, 8),
    color="skyblue",
    edgecolor="black"
)

plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.savefig("outputs/visualizations/histograms.png")
plt.show()

# Boxplots
plt.figure(figsize=(12, 7))

for i, col in enumerate(feature_cols, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(data=df, y=col, color="lightgreen")
    plt.title(f"Boxplot of {col}")

plt.tight_layout()
plt.savefig("outputs/visualizations/boxplots.png")
plt.show()

# Pairplot
sns.pairplot(
    df,
    hue=target_col,
    diag_kind="hist"
)

plt.savefig("outputs/visualizations/pairplot.png")
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    df[feature_cols].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/visualizations/correlation.png")
plt.show()

# =====================================================
# 5. FEATURE AND TARGET SEPARATION
# =====================================================

X = df[feature_cols]
y = df[target_col].astype(str)

# =====================================================
# 6. TRAIN TEST SPLITTING
# =====================================================

print("\n========== TRAIN TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

# =====================================================
# 7. MISSING VALUE IMPUTATION
# =====================================================

# Fit imputer only on training data
imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=feature_cols,
    index=X_train.index
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=feature_cols,
    index=X_test.index
)

# =====================================================
# 8. FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# 9. CHECK CLASS IMBALANCE AND OPTIONAL SMOTE
# =====================================================

print("\n========== SMOTE CHECK ==========")

print(y_train.value_counts())

class_counts = y_train.value_counts()

imbalance_ratio = (
    class_counts.max() / class_counts.min()
)

if imbalance_ratio > 1.5 and class_counts.min() > 1:

    k = min(5, class_counts.min() - 1)

    smote = SMOTE(
        random_state=42,
        k_neighbors=k
    )

    X_train_scaled, y_train = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    print("\nSMOTE Applied Successfully!")

else:
    print("\nDataset is balanced.")
    print("SMOTE is not required.")

print("\nTraining Data After SMOTE Check:")
print(pd.Series(y_train).value_counts())

# =====================================================
# 10. MODEL INITIALIZATION
# =====================================================

print("\n========== MODEL TRAINING ==========")

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    )
}

results = []
trained_models = {}

# =====================================================
# 11. TRAIN AND EVALUATE MODELS
# =====================================================

for name, model in models.items():

    print("\n===================================")
    print("MODEL:", name)
    print("===================================")

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    trained_models[name] = model

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100
    })

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.unique(y)
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=np.unique(y),
        yticklabels=np.unique(y)
    )

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"outputs/visualizations/{filename}_confusion_matrix.png"
    )

    plt.show()

# =====================================================
# 12. MODEL COMPARISON
# =====================================================

print("\n========== MODEL COMPARISON ==========")

results_df = pd.DataFrame(results)

print(results_df.round(2))

results_df.to_csv(
    "outputs/results/model_comparison.csv",
    index=False
)

# Comparison graph
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Performance Comparison of ML Algorithms")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "outputs/visualizations/model_comparison.png"
)

plt.show()

# =====================================================
# 13. BEST MODEL
# =====================================================

best_model_name = results_df.loc[
    results_df["Accuracy"].idxmax(),
    "Model"
]

print("\nBest Model:", best_model_name)

best_model = trained_models[best_model_name]

# =====================================================
# 14. NEW FLOWER PREDICTION
# =====================================================

print("\n========== NEW FLOWER PREDICTION ==========")

# Example flower measurements:
# SepalLengthCm, SepalWidthCm,
# PetalLengthCm, PetalWidthCm

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=feature_cols
)

new_flower_imputed = imputer.transform(new_flower)

new_flower_scaled = scaler.transform(new_flower_imputed)

prediction = best_model.predict(new_flower_scaled)

print("New Flower Measurements:")
print(new_flower)

print("\nPredicted Flower Species:", prediction[0])

# =====================================================
# 15. SAVE FINAL REPORT
# =====================================================

with open(
    "outputs/results/project_summary.txt",
    "w"
) as file:

    file.write("IRIS FLOWER CLASSIFICATION PROJECT\n\n")
    file.write(results_df.to_string(index=False))
    file.write("\n\nBest Model: " + best_model_name)
    file.write("\nPredicted Species: " + str(prediction[0]))

print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("Check outputs folder for results.")
print("===================================")
