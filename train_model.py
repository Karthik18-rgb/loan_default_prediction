import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score,roc_auc_score,roc_curve,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

os.makedirs("model", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)

df = pd.read_csv("data/loan_dataset.csv")
df['delinquency_history'] = df['delinquency_history'].map({'Yes': 1, 'No': 0})

for col in df.columns:
    if df[col].dtype == "object":
        unique_vals = df[col].dropna().unique()
        if set(unique_vals).issubset({'Yes', 'No'}):
            df[col] = df[col].map({'Yes': 1, 'No': 0})

df['default'] = df['loan_paid_back'].apply(lambda x: 0 if x == 1 else 1)

X = df.drop(['loan_paid_back', 'default'], axis=1)
y = df['default']

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

numeric_pipeline = Pipeline(steps=[('imputer', SimpleImputer(strategy="median")),
                                   ('scaler', StandardScaler())])
categorical_pipeline = Pipeline(steps=[('imputer', SimpleImputer(strategy="most_frequent")),
                                   ('one-hot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(transformers=[('num', numeric_pipeline, numeric_features),
                                               ('cat', categorical_pipeline, categorical_features)])

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
xgb_model = XGBClassifier(n_estimators=200, random_state=42, eval_metric='logloss', max_depth=5, learning_rate=0.1)

rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', rf_model)])
xgb_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', xgb_model)])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)

rf_pipeline.fit(X_train, y_train)
xgb_pipeline.fit(X_train, y_train)

def evaluate_model(name, model):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    print(f"{name} F1 Score:", f1)
    print(f"{name} ROC AUC:", roc)
    return f1, roc, y_prob

rf_f1, rf_roc, rf_prob = evaluate_model("Random Forest", rf_pipeline)
xgb_f1, xgb_roc, xgb_prob = evaluate_model("XGBoost", xgb_pipeline)

if xgb_f1 > rf_f1:
    best_model = xgb_pipeline
    best_prob = xgb_prob
    best_f1 = xgb_f1
    best_roc = xgb_roc
else:
    best_model = rf_pipeline
    best_prob = rf_prob
    best_f1 = rf_f1
    best_roc = rf_roc    

joblib.dump(best_model, "model/best_model.pkl")

y_test_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_test_pred)
np.save("model/confusion_matrix.npy", cm)

with open("model\metrics.txt","w") as f:
    f.write(f"F1 Score: {best_f1:.4f}\n")
    f.write(f"ROC AUC Score: {best_roc:.4f}\n")

fpr, tpr, _ = roc_curve(y_test, best_prob)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Loan Default Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("screenshots/roc_curve.png")
plt.close()

np.save("model/roc_data.npy", [fpr, tpr])


print("Best model saved to model/best_model.pkl")
print("Metrics saved to model/metrics.txt")
print("ROC curve saved to screenshots/roc_curve.png")
