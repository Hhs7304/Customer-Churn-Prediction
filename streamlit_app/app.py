"""
streamlit_app/app.py — Streamlit frontend for churn prediction MVP.
Run with: streamlit run streamlit_app/app.py
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json

# ─── Config ──────────────────────────────────────────────────────────────────

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; color: #e0e0e0; }
    .metric-card {
        background: #1e2130;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2d3148;
        text-align: center;
    }
    .risk-high   { color: #ff4b4b; font-size: 2rem; font-weight: 700; }
    .risk-medium { color: #ffa500; font-size: 2rem; font-weight: 700; }
    .risk-low    { color: #00c853; font-size: 2rem; font-weight: 700; }
    .factor-tag {
        background: #2d3148;
        border-left: 3px solid #7c6af7;
        padding: 8px 14px;
        border-radius: 0 8px 8px 0;
        margin: 6px 0;
        font-size: 0.9rem;
    }
    h1 { color: #7c6af7 !important; }
    .stTabs [data-baseweb="tab"] { color: #a0a0b0; }
    .stTabs [aria-selected="true"] { color: #7c6af7 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📉 Churn Predictor")
    st.caption("Powered by XGBoost + FastAPI")
    st.divider()

    # API health check
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200 and r.json().get("model_loaded"):
            st.success("✅ API Connected")
        else:
            st.warning("⚠️ API up but model not loaded")
    except:
        st.error("❌ API Offline\nStart with: uvicorn api.main:app --reload")

    st.divider()
    st.caption("Built with Streamlit + FastAPI + XGBoost")

# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📁 Batch Upload", "📊 Model Metrics"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Prediction
# ═══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.header("Predict Churn for a Single Customer")
    st.caption("Fill in the customer details below and click Predict.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Demographics")
        gender        = st.selectbox("Gender",         ["Male", "Female"])
        senior        = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner       = st.selectbox("Partner",        ["Yes", "No"])
        dependents    = st.selectbox("Dependents",     ["Yes", "No"])
        tenure        = st.slider("Tenure (months)",   1, 72, 12)

    with col2:
        st.subheader("🌐 Services")
        phone         = st.selectbox("Phone Service",     ["Yes", "No"])
        multi         = st.selectbox("Multiple Lines",    ["Yes", "No", "No phone service"])
        internet      = st.selectbox("Internet Service",  ["DSL", "Fiber optic", "No"])
        security      = st.selectbox("Online Security",   ["Yes", "No", "No internet service"])
        backup        = st.selectbox("Online Backup",     ["Yes", "No", "No internet service"])
        protection    = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech          = st.selectbox("Tech Support",      ["Yes", "No", "No internet service"])
        tv            = st.selectbox("Streaming TV",      ["Yes", "No", "No internet service"])
        movies        = st.selectbox("Streaming Movies",  ["Yes", "No", "No internet service"])

    with col3:
        st.subheader("💳 Billing")
        contract      = st.selectbox("Contract",        ["Month-to-month", "One year", "Two year"])
        paperless     = st.selectbox("Paperless Billing",["Yes","No"])
        payment       = st.selectbox("Payment Method",  [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly       = st.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0, step=0.5)
        total         = st.number_input("Total Charges ($)",   18.0, 9000.0, 1500.0, step=50.0)

    st.divider()
    predict_btn = st.button("🚀 Predict Churn", type="primary", use_container_width=True)

    if predict_btn:
        payload = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": multi,
            "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
        with st.spinner("Predicting..."):
            try:
                res  = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                data = res.json()

                st.divider()
                r1, r2, r3 = st.columns(3)

                prob       = data["churn_probability"]
                risk_level = data["risk_level"]
                color_map  = {"High": "#ff4b4b", "Medium": "#ffa500", "Low": "#00c853"}
                color      = color_map[risk_level]

                with r1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="color:#a0a0b0;font-size:0.9rem">Churn Probability</div>
                        <div style="color:{color};font-size:2.2rem;font-weight:700">{prob*100:.1f}%</div>
                    </div>""", unsafe_allow_html=True)

                with r2:
                    icon = "🔴" if risk_level=="High" else ("🟡" if risk_level=="Medium" else "🟢")
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="color:#a0a0b0;font-size:0.9rem">Risk Level</div>
                        <div style="color:{color};font-size:2.2rem;font-weight:700">{icon} {risk_level}</div>
                    </div>""", unsafe_allow_html=True)

                with r3:
                    verdict = "Will Churn" if data["churn_prediction"] else "Will Stay"
                    v_color = "#ff4b4b" if data["churn_prediction"] else "#00c853"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="color:#a0a0b0;font-size:0.9rem">Prediction</div>
                        <div style="color:{v_color};font-size:2.2rem;font-weight:700">{verdict}</div>
                    </div>""", unsafe_allow_html=True)

                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode  = "gauge+number",
                    value = prob * 100,
                    number= {"suffix": "%", "font": {"color": color, "size": 36}},
                    gauge = {
                        "axis":  {"range": [0, 100], "tickcolor": "#555"},
                        "bar":   {"color": color},
                        "steps": [
                            {"range": [0, 40],  "color": "#1a2f1a"},
                            {"range": [40, 70], "color": "#2f2a1a"},
                            {"range": [70, 100],"color": "#2f1a1a"},
                        ],
                        "threshold": {"line": {"color": "white", "width": 2}, "value": prob*100}
                    },
                    title = {"text": "Churn Risk Gauge", "font": {"color": "#a0a0b0"}}
                ))
                fig.update_layout(
                    paper_bgcolor="#1e2130", font_color="#e0e0e0", height=280,
                    margin=dict(t=60, b=10, l=30, r=30)
                )
                st.plotly_chart(fig, use_container_width=True)

                # Risk factors
                st.subheader("⚠️ Top Risk Factors")
                for factor in data["top_risk_factors"]:
                    st.markdown(f'<div class="factor-tag">• {factor}</div>', unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error calling API: {e}\nMake sure the API is running.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Upload
# ═══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.header("Batch Churn Prediction")
    st.caption("Upload a CSV file with customer data to get predictions for all rows.")

    st.info("""
    **Expected CSV columns:**
    gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
    InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
    StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
    MonthlyCharges, TotalCharges
    """)

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_preview = pd.read_csv(uploaded)
        st.subheader("Preview (first 5 rows)")
        st.dataframe(df_preview.head(), use_container_width=True)

        if st.button("🔄 Run Batch Prediction", type="primary"):
            uploaded.seek(0)
            with st.spinner(f"Predicting {len(df_preview)} customers..."):
                try:
                    res  = requests.post(
                        f"{API_URL}/predict/batch",
                        files={"file": ("data.csv", uploaded, "text/csv")},
                        timeout=30
                    )
                    data = res.json()

                    b1, b2, b3 = st.columns(3)
                    b1.metric("Total Customers",    data["total_customers"])
                    b2.metric("Predicted Churners", data["predicted_churners"])
                    b3.metric("Churn Rate",         f"{data['churn_rate']*100:.1f}%")

                    pred_df = pd.DataFrame(data["predictions"])

                    # Distribution chart
                    fig2 = px.histogram(
                        pred_df, x="churn_probability", nbins=20,
                        color_discrete_sequence=["#7c6af7"],
                        title="Churn Probability Distribution",
                        labels={"churn_probability": "Churn Probability"}
                    )
                    fig2.update_layout(
                        paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                        font_color="#e0e0e0", height=300,
                        margin=dict(t=40, b=20, l=20, r=20)
                    )
                    st.plotly_chart(fig2, use_container_width=True)

                    # Risk breakdown
                    risk_counts = pred_df["risk_level"].value_counts().reset_index()
                    fig3 = px.pie(
                        risk_counts, names="risk_level", values="count",
                        color="risk_level",
                        color_discrete_map={"High":"#ff4b4b","Medium":"#ffa500","Low":"#00c853"},
                        title="Risk Level Breakdown"
                    )
                    fig3.update_layout(
                        paper_bgcolor="#1e2130", font_color="#e0e0e0",
                        height=300, margin=dict(t=40, b=20, l=20, r=20)
                    )
                    st.plotly_chart(fig3, use_container_width=True)

                    st.subheader("All Predictions")
                    st.dataframe(pred_df, use_container_width=True)

                    csv_out = pred_df.to_csv(index=False).encode()
                    st.download_button(
                        "⬇️ Download Predictions CSV",
                        csv_out, "churn_predictions.csv", "text/csv"
                    )

                except Exception as e:
                    st.error(f"Batch prediction error: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Model Metrics
# ═══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.header("Model Performance Metrics")

    try:
        r = requests.get(f"{API_URL}/metrics", timeout=5)
        m = r.json()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AUC-ROC",       f"{m['auc']:.4f}")
        m2.metric("Training Size",  m["train_size"])
        m3.metric("Test Size",      m["test_size"])
        m4.metric("Dataset Churn Rate", f"{m['churn_rate']*100:.1f}%")

        col_a, col_b = st.columns(2)

        with col_a:
            # Feature importance
            fi = m["feature_importance"]
            fi_df = pd.DataFrame(list(fi.items()), columns=["Feature","Importance"])
            fi_df = fi_df.sort_values("Importance", ascending=True)
            fig4 = px.bar(
                fi_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="Purples",
                title="Top Feature Importances"
            )
            fig4.update_layout(
                paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                font_color="#e0e0e0", height=400,
                margin=dict(t=40, b=20, l=20, r=20),
                showlegend=False
            )
            st.plotly_chart(fig4, use_container_width=True)

        with col_b:
            # ROC Curve
            roc = m["roc_curve"]
            fig5 = go.Figure()
            fig5.add_trace(go.Scatter(
                x=roc["fpr"], y=roc["tpr"],
                mode="lines", name=f'AUC = {roc["auc"]}',
                line=dict(color="#7c6af7", width=2)
            ))
            fig5.add_trace(go.Scatter(
                x=[0,1], y=[0,1], mode="lines",
                line=dict(color="#555", dash="dash"), name="Random"
            ))
            fig5.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                font_color="#e0e0e0", height=400,
                margin=dict(t=40, b=20, l=20, r=20)
            )
            st.plotly_chart(fig5, use_container_width=True)

        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = m["confusion_matrix"]
        cm_fig = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Stayed", "Churned"], y=["Stayed", "Churned"],
            color_continuous_scale="Purples",
            text_auto=True, title="Confusion Matrix"
        )
        cm_fig.update_layout(
            paper_bgcolor="#1e2130", font_color="#e0e0e0",
            height=350, margin=dict(t=40, b=20, l=20, r=20)
        )
        st.plotly_chart(cm_fig, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load metrics: {e}\nMake sure the API is running.")
