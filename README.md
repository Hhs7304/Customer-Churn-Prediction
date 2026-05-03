# 📉 Customer Churn Prediction MVP

> A full-stack Machine Learning web app that predicts whether a telecom customer will churn — built with **Gradient Boosting + FastAPI + Streamlit**.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 What is this?

This project helps telecom companies **identify customers who are likely to cancel** their subscription before they actually do. By predicting churn early, businesses can take proactive action — offering discounts, better plans, or dedicated support — to retain valuable customers.

**Input:** Customer details (contract type, tenure, monthly charges, services used)
**Output:** Churn probability (0–100%), risk level (High / Medium / Low), and top risk factors

---

## 🖥️ Demo

| Single Prediction | Batch Upload | Model Metrics |
|---|---|---|
| Fill in customer details | Upload a CSV of customers | View AUC-ROC, feature importance |
| Get instant churn probability | Download predictions as CSV | Confusion matrix & ROC curve |

---

## 🏗️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| ML Model | scikit-learn (Gradient Boosting) | Predicts churn probability |
| Backend | FastAPI + Uvicorn | REST API serving predictions |
| Frontend | Streamlit | Interactive web UI |
| Data | Synthetic Telco dataset | 5,000 customer records |

---

## 📁 Project Structure

```
churn-prediction/
├── api/
│   ├── __init__.py
│   └── main.py              ← FastAPI backend
├── model/
│   ├── train.py             ← Train & save the ML model
│   ├── churn_model.pkl      ← Saved model (auto-generated)
│   ├── encoders.pkl         ← Label encoders (auto-generated)
│   ├── scaler.pkl           ← Feature scaler (auto-generated)
│   └── metrics.json         ← Model performance metrics
├── streamlit_app/
│   └── app.py               ← Streamlit frontend
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/churn-prediction.git
cd churn-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model *(run once)*

```bash
python model/train.py
```

Expected output:
```
Generating Telco data (5000 customers)...
Balancing classes...
Training Gradient Boosting Classifier...
AUC-ROC: 0.71
Done! Saved: model/churn_model.pkl
```

### 4. Start the backend API

Open **Terminal 1:**
```bash
uvicorn api.main:app --reload --port 8000
```
✅ API running at: http://localhost:8000

### 5. Start the frontend app

Open **Terminal 2:**
```bash
# Windows
streamlit run streamlit_app\app.py

# Mac / Linux
streamlit run streamlit_app/app.py
```
✅ App running at: http://localhost:8501

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/health` | API & model status |
| `GET` | `/metrics` | Model performance metrics |
| `POST` | `/predict` | Single customer prediction |
| `POST` | `/predict/batch` | Batch CSV prediction |

Interactive API docs available at: **http://localhost:8000/docs**

---

## 🧠 ML Pipeline

```
Raw Data → Preprocessing → Feature Engineering → Class Balancing → Model Training → Evaluation → Deployment
```

1. **Data** — 5,000 synthetic Telco-style customer records
2. **Preprocessing** — Label encoding for categoricals, StandardScaler for numerics
3. **Class balancing** — Oversampling of minority class (churned customers)
4. **Model** — Gradient Boosting Classifier (scikit-learn)
5. **Evaluation** — AUC-ROC: ~0.71, with Precision, Recall, F1-Score

### Key churn signals the model learns:
- Month-to-month contract type
- Low customer tenure (< 12 months)
- Fiber optic internet service
- No online security subscription
- High monthly charges (> $80)
- Electronic check payment method

---

## 🔧 Use the Real Kaggle Dataset

1. Download from [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. Save as `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. In `model/train.py`, replace the `generate_telco_data()` call with:

```python
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["Churn"] = (df["Churn"] == "Yes").astype(int)
```

4. Re-run `python model/train.py`

---

## ❗ Troubleshooting

| Problem | Fix |
|---|---|
| `File does not exist: app.py` | Use backslash on Windows: `streamlit run streamlit_app\app.py` |
| `API Offline` shown in the app | Make sure Terminal 1 (uvicorn) is still running |
| `ModuleNotFoundError` | Run `pip install <module-name>` |
| `churn_model.pkl not found` | Run `python model\train.py` first |
| `Address already in use` | Change port: `uvicorn api.main:app --port 8001` |

---

## 📌 Requirements

- Python 3.9+
- pip

All dependencies are listed in `requirements.txt`.

---

## 📄 License

This project is licensed under the MIT License — free to use, modify, and distribute.

---

## 🙌 Acknowledgements

- Dataset inspired by [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Built with [FastAPI](https://fastapi.tiangolo.com/), [Streamlit](https://streamlit.io/), and [scikit-learn](https://scikit-learn.org/)

---

> Built as an MVP to demonstrate end-to-end ML deployment. Contributions and improvements are welcome!
