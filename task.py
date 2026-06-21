import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ==========================================
# 1. LOAD AND PREPARE DATA
# ==========================================
# Replace 'creditcard.csv' with your actual dataset path
try:
    df = pd.read_csv('creditcard.csv')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found. Please provide the correct file path.")
    # Creating a dummy placeholder dataset for demonstration purposes if file is missing
    print("Generating synthetic data for demonstration...")
    from sklearn.datasets import make_classification
    X_dummy, y_dummy = make_classification(n_samples=5000, n_features=30, weights=[0.99, 0.01], random_state=42)
    df = pd.DataFrame(X_dummy)
    df['Class'] = y_dummy
    df.rename(columns={0: 'Amount', 1: 'Time'}, inplace=True)

# Assuming the target column is named 'Class' (0 = Legitimate, 1 = Fraud)
X = df.drop(columns=['Class'])
y = df['Class']

# ==========================================
# 2. TRAIN-TEST SPLIT & SCALING
# ==========================================
# Split the data (80% training, 20% testing) ensuring class proportions are kept (stratify)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 3. EXPERIMENTING WITH ALGORITHMS
# ==========================================
# Defining the models. We use 'class_weight="balanced"' to handle the heavily imbalanced dataset.
models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', max_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42)
}

# Evaluate each model
for name, model in models.items():
    print("\n" + "="*50)
    print(f"Training and Evaluating: {name}")
    print("="*50)
    
    # Fit the model
    # Note: Use scaled data for Logistic Regression, though Trees don't strictly require it
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    
    # Evaluate Performance
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    if y_prob is not None:
        print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")