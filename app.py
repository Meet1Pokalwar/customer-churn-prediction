import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="✈️",
    layout="wide",
)

# ── Red/Orange Theme CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global background ── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #1A0A00 !important;
    color: #F5E6D3 !important;
}
[data-testid="stSidebar"] {
    background-color: #2A0F00 !important;
    border-right: 2px solid #FF4500;
}
[data-testid="stSidebar"] * { color: #F5E6D3 !important; }

/* ── Headers ── */
h1 { color: #FF6B35 !important; font-family: 'Segoe UI', sans-serif; font-weight: 800; }
h2, h3 { color: #FF8C42 !important; font-family: 'Segoe UI', sans-serif; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #2A0F00, #3D1500);
    border: 1px solid #FF4500;
    border-radius: 12px;
    padding: 14px 20px;
    box-shadow: 0 0 12px rgba(255,69,0,0.3);
}
[data-testid="stMetricLabel"] { color: #FFA07A !important; font-size: 13px; font-weight: 600; }
[data-testid="stMetricValue"] { color: #FF6B35 !important; font-size: 30px; font-weight: 800; }

/* ── Labels ── */
label, .stSlider label, .stSelectbox label { color: #FFA07A !important; font-weight: 500; }
.stRadio label { color: #FFA07A !important; }

/* ── Primary button ── */
.stButton > button {
    background: linear-gradient(135deg, #FF4500, #FF6B35, #FF8C00) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    padding: 12px 0 !important;
    box-shadow: 0 4px 15px rgba(255,69,0,0.5) !important;
    letter-spacing: 0.5px !important;
    transition: 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; transform: scale(1.01); }

/* ── Divider ── */
hr { border-color: #FF4500; opacity: 0.4; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border: 1px solid #FF4500 !important; border-radius: 8px; }

/* ── Selectbox / inputs ── */
[data-baseweb="select"] { background-color: #2A0F00 !important; border-color: #FF4500 !important; }
[data-baseweb="input"]  { background-color: #2A0F00 !important; border-color: #FF4500 !important; }

/* ── Slider accent ── */
[data-testid="stSlider"] [role="slider"] { background: #FF4500 !important; }

/* ── Table ── */
table { background: #2A0F00 !important; color: #F5E6D3 !important; border-radius: 8px; }
th { background: #FF4500 !important; color: white !important; font-weight: 700; }
td { border-color: #3D1500 !important; }
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ── Encoding maps ─────────────────────────────────────────────────────────────
frequent_flyer_map = {"No": 0, "No Record": 1, "Yes": 2}
income_map         = {"High Income": 0, "Low Income": 1, "Middle Income": 2}
social_media_map   = {"No": 0, "Yes": 1}
hotel_booked_map   = {"No": 0, "Yes": 1}

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ✈️ Churn Predictor")
st.sidebar.markdown("**B.Tech Gen AI — Final Project**")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["🏠 Home", "🔍 Predict Churn", "📊 Model Info"])
st.sidebar.markdown("---")
st.sidebar.markdown("<small style='color:#FFA07A'>Powered by Random Forest · scikit-learn</small>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("<h1>🔥 Customer Churn Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#FFA07A;font-size:17px;'>Travel Industry · Random Forest Classifier · End-to-End ML Project</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("🎯 Model Accuracy", "89.01%")
    col2.metric("📈 AUC-ROC Score", "0.93")
    col3.metric("📋 Training Records", "763")

    st.markdown("---")
    st.markdown("### 💡 What is Customer Churn?")
    st.markdown("""
    <div style='background:#2A0F00;padding:20px 24px;border-radius:12px;
                border-left:5px solid #FF4500;color:#F5E6D3;line-height:1.9;
                box-shadow:0 0 16px rgba(255,69,0,0.2)'>
    Customer churn is when a customer <b style='color:#FF6B35'>stops using a company's services</b>
    and switches to a competitor. In the travel industry this means customers who stop booking
    flights, hotels, or packages.<br><br>
    Predicting churn <b style='color:#FF8C00'>before it happens</b> allows businesses to retain
    customers proactively and save revenue — retaining a customer costs <b style='color:#FF6B35'>5× less</b>
    than acquiring a new one.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📦 Dataset Features")

    feat_data = {
        "Feature": ["Age", "FrequentFlyer", "AnnualIncomeClass", "ServicesOpted",
                    "AccountSyncedToSocialMedia", "BookedHotelOrNot"],
        "Type": ["Numerical", "Categorical", "Categorical", "Numerical", "Categorical", "Categorical"],
        "Description": [
            "Customer age (integer)",
            "Flyer status: Yes / No / No Record",
            "Income bracket: Low / Middle / High",
            "Number of services opted (1–6)",
            "Social media linked: Yes / No",
            "Hotel booking status: Yes / No"
        ]
    }
    st.dataframe(pd.DataFrame(feat_data), use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Why boxes
    c1, c2, c3, c4 = st.columns(4)
    boxes = [
        ("💰", "5× Cheaper", "Retaining vs acquiring"),
        ("🎯", "Targeted Offers", "Personalised retention"),
        ("📈", "Higher CLV", "Customer Lifetime Value"),
        ("🔍", "Early Warning", "Identify at-risk customers"),
    ]
    for col, (icon, title, sub) in zip([c1, c2, c3, c4], boxes):
        col.markdown(f"""
        <div style='background:#2A0F00;border:1px solid #FF4500;border-radius:10px;
                    padding:16px;text-align:center;box-shadow:0 0 10px rgba(255,69,0,0.2)'>
            <div style='font-size:28px'>{icon}</div>
            <div style='color:#FF6B35;font-weight:700;font-size:15px;margin:6px 0'>{title}</div>
            <div style='color:#FFA07A;font-size:12px'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# PREDICT
# ══════════════════════════════════════════════════
elif page == "🔍 Predict Churn":
    st.markdown("<h1>🔍 Predict Customer Churn</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#FFA07A'>Fill in the customer details and hit <b>Predict</b>.</p>",
                unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        age            = st.slider("📅 Customer Age", 18, 70, 30)
        frequent_flyer = st.selectbox("✈️ Frequent Flyer", ["No", "No Record", "Yes"])
        annual_income  = st.selectbox("💰 Annual Income Class", ["Low Income", "Middle Income", "High Income"])
    with col2:
        services_opted = st.slider("🛎️ Services Opted (1–6)", 1, 6, 2)
        social_media   = st.selectbox("📱 Account Synced to Social Media", ["No", "Yes"])
        booked_hotel   = st.selectbox("🏨 Booked Hotel", ["No", "Yes"])

    st.markdown("---")

    if st.button("🚀 Predict Churn", use_container_width=True):
        inp = np.array([[
            age,
            frequent_flyer_map[frequent_flyer],
            income_map[annual_income],
            services_opted,
            social_media_map[social_media],
            hotel_booked_map[booked_hotel],
        ]])
        pred = model.predict(inp)[0]
        prob = model.predict_proba(inp)[0][1]

        st.markdown("---")
        r1, r2 = st.columns(2)

        with r1:
            if pred == 1:
                st.markdown(f"""
                <div style='background:#2A0000;border:2px solid #FF4500;border-radius:12px;
                            padding:20px;box-shadow:0 0 20px rgba(255,69,0,0.4)'>
                    <div style='font-size:32px;margin-bottom:8px'>⚠️</div>
                    <div style='color:#FF4500;font-size:22px;font-weight:800'>CHURNED</div>
                    <div style='color:#FFA07A;font-size:16px;margin:8px 0'>
                        Churn Probability: <b style='color:#FF6B35;font-size:20px'>{prob*100:.1f}%</b>
                    </div>
                    <hr style='border-color:#FF4500;opacity:0.3'>
                    <div style='color:#F5E6D3;font-size:13px'>
                        🔴 This customer is <b>at high risk</b> of churning.<br>
                        Consider offering loyalty rewards or personalised discounts immediately.
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style='background:#001A00;border:2px solid #FF8C00;border-radius:12px;
                            padding:20px;box-shadow:0 0 20px rgba(255,140,0,0.3)'>
                    <div style='font-size:32px;margin-bottom:8px'>✅</div>
                    <div style='color:#FF8C00;font-size:22px;font-weight:800'>NOT CHURNED</div>
                    <div style='color:#FFA07A;font-size:16px;margin:8px 0'>
                        Churn Probability: <b style='color:#FF8C00;font-size:20px'>{prob*100:.1f}%</b>
                    </div>
                    <hr style='border-color:#FF8C00;opacity:0.3'>
                    <div style='color:#F5E6D3;font-size:13px'>
                        🟠 This customer is <b>likely to stay</b>.<br>
                        Continue providing excellent service to maintain their loyalty.
                    </div>
                </div>""", unsafe_allow_html=True)

        with r2:
            fig, ax = plt.subplots(figsize=(5, 3.2))
            fig.patch.set_facecolor("#1A0A00")
            ax.set_facecolor("#2A0F00")
            bars = ax.bar(["Not Churn", "Churn"], [1 - prob, prob],
                          color=["#FF8C00", "#FF4500"], edgecolor="#3D1500", linewidth=1.2, width=0.5)
            for bar, val in zip(bars, [1 - prob, prob]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                        f"{val*100:.1f}%", ha="center", color="white",
                        fontsize=13, fontweight="bold")
            ax.set_ylim(0, 1.25)
            ax.set_ylabel("Probability", color="#FFA07A")
            ax.set_title("Prediction Probabilities", color="#FF6B35", fontweight="bold", fontsize=13)
            ax.tick_params(colors="#FFA07A")
            for spine in ax.spines.values():
                spine.set_edgecolor("#3D1500")
            plt.tight_layout()
            st.pyplot(fig)

# ══════════════════════════════════════════════════
# MODEL INFO
# ══════════════════════════════════════════════════
elif page == "📊 Model Info":
    st.markdown("<h1>📊 Model Information & Performance</h1>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🌲 Random Forest — Key Parameters")
    params = model.get_params()
    param_df = pd.DataFrame(list(params.items()), columns=["Parameter", "Value"])
    st.dataframe(param_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 📈 Feature Importance")

    feature_names = ["Age", "FrequentFlyer", "AnnualIncomeClass",
                     "ServicesOpted", "AccountSyncedToSocialMedia", "BookedHotelOrNot"]
    importances   = model.feature_importances_
    fi_df = (pd.DataFrame({"Feature": feature_names, "Importance": importances})
               .sort_values("Importance", ascending=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor("#1A0A00")
    ax.set_facecolor("#2A0F00")
    fire_colors = ["#FF4500", "#FF5722", "#FF6B35", "#FF7043", "#FF8C00", "#FFA07A"]
    bars = ax.barh(fi_df["Feature"], fi_df["Importance"],
                   color=fire_colors, edgecolor="#3D1500", linewidth=0.8)
    for bar, val in zip(bars, fi_df["Importance"]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", color="#F5E6D3", fontsize=11, fontweight="bold")
    ax.set_xlabel("Importance Score", color="#FFA07A")
    ax.set_title("Feature Importance — Random Forest", color="#FF6B35",
                 fontweight="bold", fontsize=13)
    ax.tick_params(colors="#FFA07A")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_edgecolor("#3D1500")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 📋 Performance Summary")
    perf = pd.DataFrame({
        "Metric": ["Accuracy", "AUC-ROC", "Precision (Churned)", "Recall (Churned)", "F1-Score (Churned)"],
        "Score":  ["89.01%",   "0.9300",  "82%",                 "69%",              "75%"],
    })
    st.table(perf)

    st.markdown("---")
    st.markdown("""
    <div style='background:#2A0F00;border:1px solid #FF4500;border-radius:12px;
                padding:18px 22px;box-shadow:0 0 14px rgba(255,69,0,0.2)'>
        <b style='color:#FF6B35'>Project:</b> <span style='color:#F5E6D3'>Customer Churn Prediction using Random Forest</span><br>
        <b style='color:#FF6B35'>Course:</b>  <span style='color:#F5E6D3'>B.Tech – Gen AI (2nd Semester)</span><br>
        <b style='color:#FF6B35'>Algorithm:</b> <span style='color:#F5E6D3'>Random Forest Classifier (scikit-learn)</span><br>
        <b style='color:#FF6B35'>Deployment:</b> <span style='color:#F5E6D3'>Streamlit Cloud</span>
    </div>
    """, unsafe_allow_html=True)
