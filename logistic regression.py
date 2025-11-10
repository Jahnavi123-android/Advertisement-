import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score
# Path to your CSV file
file_path = r"C:\Users\AK\OneDrive\Desktop\Artificial Intelligence\Logistic regression\assingment\advertising.csv"

# Load the CSV
df = pd.read_csv(file_path)

# -----------------------------
# Data Cleaning
# -----------------------------
# Select only numeric features for correlation and modeling
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print("\nNumeric columns available:", numeric_cols)

# Drop rows with missing values in numeric or target
df = df.dropna(subset=numeric_cols + ['Clicked on Ad'])

# -----------------------------
# Exploratory Data Analysis
# -----------------------------
# Correlation Heatmap (only numeric)
plt.figure(figsize=(8, 6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.show()

# Distribution of Target
plt.figure(figsize=(6, 4))
sns.countplot(x='Clicked on Ad', data=df)
plt.title("Distribution of Clicked on Ad")
plt.xlabel("Clicked on Ad (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# Example Scatter Plots
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
sns.scatterplot(x='Daily Time Spent on Site', y='Age', hue='Clicked on Ad', data=df)
plt.title("Time Spent vs Age (Colored by Ad Click)")

plt.subplot(1, 2, 2)
sns.scatterplot(x='Daily Internet Usage', y='Area Income', hue='Clicked on Ad', data=df)
plt.title("Internet Usage vs Income (Colored by Ad Click)")

plt.tight_layout()
plt.show()

# -----------------------------
# Logistic Regression
# -----------------------------
# Features and Target
# pick numeric predictors (not including target)
feature_cols = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage']
X = df[feature_cols]
y = df['Clicked on Ad']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# -----------------------------
# Evaluation
# -----------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nAccuracy Score:", accuracy_score(y_test, y_pred))

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.2f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

plt.figure(figsize=(12, 6))
for i, col in enumerate(['Daily Time Spent on Site', 'Age', 'Daily Internet Usage', 'Area Income']):
    plt.subplot(2, 2, i+1)
    sns.violinplot(x='Clicked on Ad', y=col, data=df, palette="muted")
    plt.title(f"Distribution of {col} by Ad Click")
plt.tight_layout()
plt.show()
