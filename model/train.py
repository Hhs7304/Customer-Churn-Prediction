"""
train.py — Train the churn prediction model using scikit-learn only.
Run: python model/train.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from sklearn.utils import resample
import joblib, os, json

CATEGORICAL_COLS = [
    "gender","Partner","Dependents","PhoneService","MultipleLines",
    "InternetService","OnlineSecurity","OnlineBackup","DeviceProtection",
    "TechSupport","StreamingTV","StreamingMovies","Contract",
    "PaperlessBilling","PaymentMethod"
]
NUMERIC_COLS = ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"]

def generate_telco_data(n=5000, seed=42):
    np.random.seed(seed)
    df = pd.DataFrame({
        "customerID":       [f"C{i:05d}" for i in range(n)],
        "gender":           np.random.choice(["Male","Female"], n),
        "SeniorCitizen":    np.random.choice([0,1], n, p=[0.84,0.16]),
        "Partner":          np.random.choice(["Yes","No"], n),
        "Dependents":       np.random.choice(["Yes","No"], n, p=[0.3,0.7]),
        "tenure":           np.random.randint(1, 72, n),
        "PhoneService":     np.random.choice(["Yes","No"], n, p=[0.9,0.1]),
        "MultipleLines":    np.random.choice(["Yes","No","No phone service"], n),
        "InternetService":  np.random.choice(["DSL","Fiber optic","No"], n, p=[0.34,0.44,0.22]),
        "OnlineSecurity":   np.random.choice(["Yes","No","No internet service"], n),
        "OnlineBackup":     np.random.choice(["Yes","No","No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes","No","No internet service"], n),
        "TechSupport":      np.random.choice(["Yes","No","No internet service"], n),
        "StreamingTV":      np.random.choice(["Yes","No","No internet service"], n),
        "StreamingMovies":  np.random.choice(["Yes","No","No internet service"], n),
        "Contract":         np.random.choice(["Month-to-month","One year","Two year"], n, p=[0.55,0.24,0.21]),
        "PaperlessBilling": np.random.choice(["Yes","No"], n, p=[0.59,0.41]),
        "PaymentMethod":    np.random.choice(["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"], n),
        "MonthlyCharges":   np.round(np.random.uniform(18, 118, n), 2),
        "TotalCharges":     np.round(np.random.uniform(18, 8500, n), 2),
    })
    churn_prob = (
        0.05
        + (df["Contract"]=="Month-to-month").astype(float)*0.25
        + (df["InternetService"]=="Fiber optic").astype(float)*0.10
        + (df["OnlineSecurity"]=="No").astype(float)*0.08
        + (df["tenure"]<12).astype(float)*0.12
        + (df["MonthlyCharges"]>80).astype(float)*0.06
    )
    df["Churn"] = (np.random.random(n) < np.clip(churn_prob,0,1)).astype(int)
    return df

def preprocess(df, encoders=None, scaler=None, fit=True):
    df = df.copy()
    X  = df.drop(columns=[c for c in ["customerID","Churn"] if c in df.columns])
    if fit:
        encoders = {}
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
        scaler = StandardScaler()
        X[NUMERIC_COLS] = scaler.fit_transform(X[NUMERIC_COLS])
    else:
        for col in CATEGORICAL_COLS:
            X[col] = encoders[col].transform(X[col].astype(str))
        X[NUMERIC_COLS] = scaler.transform(X[NUMERIC_COLS])
    return X, encoders, scaler

def train():
    print("Generating Telco data (5000 customers)...")
    df = generate_telco_data(5000)
    y  = df["Churn"]
    X, encoders, scaler = preprocess(df, fit=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Balance classes
    print("Balancing classes...")
    tmp = pd.concat([X_train, y_train], axis=1)
    maj = tmp[tmp["Churn"]==0]; mino = tmp[tmp["Churn"]==1]
    mino_up = resample(mino, replace=True, n_samples=len(maj), random_state=42)
    bal = pd.concat([maj, mino_up])
    X_res, y_res = bal.drop("Churn",axis=1), bal["Churn"]

    print("Training Gradient Boosting Classifier...")
    model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)
    model.fit(X_res, y_res)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]
    auc     = roc_auc_score(y_test, y_proba)
    print(f"\nAUC-ROC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Stayed","Churned"]))

    fi  = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    cm  = confusion_matrix(y_test, y_pred).tolist()

    os.makedirs("model", exist_ok=True)
    joblib.dump(model,    "model/churn_model.pkl")
    joblib.dump(encoders, "model/encoders.pkl")
    joblib.dump(scaler,   "model/scaler.pkl")
    metrics = {
        "auc": round(auc,4), "feature_importance": fi.to_dict(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(auc,4)},
        "confusion_matrix": cm, "train_size": len(X_train),
        "test_size": len(X_test), "churn_rate": round(float(y.mean()),4)
    }
    with open("model/metrics.json","w") as f:
        json.dump(metrics, f, indent=2)
    print("\nDone! Saved: model/churn_model.pkl, encoders.pkl, scaler.pkl, metrics.json")
    return metrics

if __name__ == "__main__":
    train()
