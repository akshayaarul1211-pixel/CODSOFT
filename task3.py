import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# =====================================================================
# 0. VS CODE TERMINAL CONFIGURATION (Prevents data truncation)
# =====================================================================
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
np.set_printoptions(threshold=np.inf)

print("=" * 70)
print("STARTING MACHINE LEARNING PIPELINE EXECUTION")
print("=" * 70)


# =====================================================================
# TASK 1: CREDIT CARD FRAUD DETECTION
# =====================================================================
print("\n" + "#" * 70)
print(" RUNNING TASK 1: CREDIT CARD FRAUD DETECTION")
print("#" * 70)

# 1. Synthesize Fraud Data (99% Legitimate, 1% Fraud)
np.random.seed(42)
n_fraud_samples = 5000
X_fraud = pd.DataFrame(np.random.randn(n_fraud_samples, 28), columns=[f'V{i}' for i in range(1, 29)])
X_fraud['Amount'] = np.random.uniform(1, 5000, size=n_fraud_samples)
y_fraud = np.random.choice([0, 1], p=[0.99, 0.01], size=n_fraud_samples)

# 2. Split and Scale
X_f_train, X_f_test, y_f_train, y_f_test = train_test_split(
    X_fraud, y_fraud, test_size=0.2, random_state=42, stratify=y_fraud
)
scaler_f = StandardScaler()
X_f_train_scaled = scaler_f.fit_transform(X_f_train)
X_f_test_scaled = scaler_f.transform(X_f_test)

# 3. Algorithms to Evaluate
fraud_models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', random_state=42),
    "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=50, random_state=42)
}

# 4. Finite Execution Loop
for name, model in fraud_models.items():
    model.fit(X_f_train_scaled, y_f_train)
    preds = model.predict(X_f_test_scaled)
    
    print(f"\n---> Model: {name}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_f_test, preds))
    print("Metrics Report:")
    print(classification_report(y_f_test, preds, zero_division=0))


# =====================================================================
# TASK 2: CUSTOMER CHURN PREDICTION
# =====================================================================
print("\n" + "#" * 70)
print(" RUNNING TASK 2: CUSTOMER CHURN PREDICTION")
print("#" * 70)

# 1. Synthesize Churn Data
n_churn_samples = 5000
churn_data = pd.DataFrame({
    'Age': np.random.randint(18, 70, size=n_churn_samples),
    'Tenure': np.random.randint(1, 72, size=n_churn_samples),
    'Usage_GB': np.random.uniform(10, 500, size=n_churn_samples),
    'Contract_Type': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_churn_samples),
    'Churn': np.random.choice([0, 1], p=[0.8, 0.2], size=n_churn_samples)
})

X_churn = churn_data.drop(columns=['Churn'])
y_churn = churn_data['Churn']

# 2. Pipeline Preprocessing Configuration
num_cols = ['Age', 'Tenure', 'Usage_GB']
cat_cols = ['Contract_Type']

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(drop='first'), cat_cols)
])

X_c_train, X_c_test, y_c_train, y_c_test = train_test_split(
    X_churn, y_churn, test_size=0.2, random_state=42, stratify=y_churn
)

# 3. Algorithms to Evaluate
churn_models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42),
    "Gradient Boosting (XGBoost)": XGBClassifier(n_estimators=50, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')
}

# 4. Finite Execution Loop
for name, model in churn_models.items():
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    pipeline.fit(X_c_train, y_c_train)
    
    preds = pipeline.predict(X_c_test)
    probs = pipeline.predict_proba(X_c_test)[:, 1]
    
    print(f"\n---> Model: {name}")
    print(f"ROC-AUC Score: {roc_auc_score(y_c_test, probs):.4f}")
    print("Classification Report:")
    print(classification_report(y_c_test, preds, target_names=['Retained', 'Churned']))

print("\n" + "=" * 70)
print("ALL TASKS COMPLETED SUCCESSFULLY. PIPELINE TERMINATED.")
print("=" * 70)