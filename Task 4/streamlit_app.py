import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ChurnGuard | Customer Churn Analytics",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom Realistic SaaS CSS ----------
st.markdown(
    """
    <style>
    /* Global background & typography */
    .stApp {
        background-color: #f4f6f9;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    /* Hide default top padding slightly */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }

    /* Hero Header */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #2563eb 100%);
        color: #ffffff;
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        font-size: 0.98rem;
        color: #cbd5e1;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.15);
        color: #e2e8f0;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        margin-top: 0.3rem;
        color: #64748b;
    }
    .accent-red { border-left: 4px solid #dc2626; }
    .accent-green { border-left: 4px solid #16a34a; }
    .accent-blue { border-left: 4px solid #2563eb; }
    .accent-amber { border-left: 4px solid #d97706; }

    /* Section Card */
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1e293b;
        margin: 1.25rem 0 0.6rem 0;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    .sidebar-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-top: 0.75rem;
        font-size: 0.84rem;
        color: #475569;
    }

    /* Empty state box */
    .empty-state {
        background: #ffffff;
        border: 2px dashed #cbd5e1;
        border-radius: 14px;
        padding: 3rem 2rem;
        text-align: center;
        color: #475569;
        margin-top: 1rem;
    }
    .empty-state h3 {
        color: #1e293b;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "churn_model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High Risk"
    elif prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def style_predictions(df: pd.DataFrame):
    def color_churn(val):
        if val == "Yes":
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        elif val == "No":
            return "background-color: #dcfce7; color: #166534; font-weight: 600;"
        return ""

    def color_risk(val):
        if val == "High Risk":
            return "color: #dc2626; font-weight: 600;"
        elif val == "Medium Risk":
            return "color: #d97706; font-weight: 600;"
        elif val == "Low Risk":
            return "color: #16a34a; font-weight: 600;"
        return ""

    styled = df.style
    if "predicted_churn" in df.columns:
        styled = styled.map(color_churn, subset=["predicted_churn"])
    if "risk_tier" in df.columns:
        styled = styled.map(color_risk, subset=["risk_tier"])
    if "churn_probability" in df.columns:
        styled = styled.format({"churn_probability": "{:.2%}"})
    return styled


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Model Settings")
    threshold = st.slider(
        "Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Customers with churn probability above this threshold are flagged as 'Yes'.",
    )

    st.markdown("---")
    st.markdown("### 📁 Data Input")
    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Risk Tier Guide</strong><br>
            🔴 <b>High Risk:</b> ≥ 70%<br>
            🟠 <b>Medium Risk:</b> 40% – 69%<br>
            🟢 <b>Low Risk:</b> &lt; 40%
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Model Info</strong><br>
            Pipeline: <code>churn_model.joblib</code><br>
            Engine: XGBoost Classifier
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Hero Banner ----------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">AI Retention Dashboard</div>
        <h1>📉 ChurnGuard — Customer Churn Prediction</h1>
        <p>Upload customer records to score churn probability, identify high-risk accounts, and export actionable retention lists.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Load Model ----------
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at `{MODEL_PATH}`. Place `churn_model.joblib` in the same folder.")
    st.stop()

model = load_model()

# ---------- Main Content ----------
if uploaded_file is None:
    st.markdown(
        """
        <div class="empty-state">
            <h3>📤 Upload a customer CSV to get started</h3>
            <p>Use the sidebar uploader to load <code>new_customers.csv</code> or any dataset matching the training schema.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

df = pd.read_csv(uploaded_file)

# Preprocessing matching predict_new.py
df_proc = df.copy()
if "TotalCharges" in df_proc.columns:
    df_proc["TotalCharges"] = pd.to_numeric(df_proc["TotalCharges"], errors="coerce")
features = df_proc.drop(columns=["Churn"], errors="ignore")

# Run predictions automatically for seamless UX
try:
    churn_probs = model.predict_proba(features)[:, 1]
except Exception as exc:
    st.error(f"Prediction failed. Please verify the CSV columns match the trained model.\n\n**Error:** {exc}")
    st.stop()

churn_preds = (churn_probs >= threshold).astype(int)

output_df = df.copy()
output_df["churn_probability"] = np.round(churn_probs, 4)
output_df["risk_tier"] = [risk_tier(p) for p in churn_probs]
output_df["predicted_churn"] = np.where(churn_preds == 1, "Yes", "No")

total_n = len(output_df)
churn_n = int(churn_preds.sum())
stay_n = total_n - churn_n
churn_rate = (churn_n / total_n * 100) if total_n else 0.0
high_risk_n = int((output_df["risk_tier"] == "High Risk").sum())

# ---------- KPI Row ----------
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card accent-blue">
            <div class="kpi-label">Total Customers</div>
            <div class="kpi-value">{total_n:,}</div>
            <div class="kpi-sub">Records scored</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card accent-red">
            <div class="kpi-label">Predicted Churn</div>
            <div class="kpi-value">{churn_n:,}</div>
            <div class="kpi-sub">{churn_rate:.1f}% churn rate</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card accent-green">
            <div class="kpi-label">Predicted Stay</div>
            <div class="kpi-value">{stay_n:,}</div>
            <div class="kpi-sub">{100 - churn_rate:.1f}% retention</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="kpi-card accent-amber">
            <div class="kpi-label">High-Risk Accounts</div>
            <div class="kpi-value">{high_risk_n:,}</div>
            <div class="kpi-sub">Probability ≥ 70%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ---------- Tabs ----------
tab_overview, tab_table, tab_raw = st.tabs(["📊 Analytics Overview", "🎯 Scored Customers", "🗂️ Raw Input"])

with tab_overview:
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-title">Risk Tier Breakdown</div>', unsafe_allow_html=True)
        tier_counts = (
            output_df["risk_tier"]
            .value_counts()
            .reindex(["High Risk", "Medium Risk", "Low Risk"], fill_value=0)
            .rename_axis("Risk Tier")
            .reset_index(name="Customers")
        )
        st.bar_chart(tier_counts.set_index("Risk Tier"), color="#2563eb", height=280)

    with right:
        st.markdown('<div class="section-title">Churn Probability Distribution</div>', unsafe_allow_html=True)
        bins = np.linspace(0, 1, 11)
        hist_counts, _ = np.histogram(churn_probs, bins=bins)
        bin_labels = [f"{int(bins[i]*100)}–{int(bins[i+1]*100)}%" for i in range(len(hist_counts))]
        hist_df = pd.DataFrame({"Probability Range": bin_labels, "Customers": hist_counts})
        st.bar_chart(hist_df.set_index("Probability Range"), color="#dc2626", height=280)

with tab_table:
    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        risk_filter = st.multiselect(
            "Filter by Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )
    with f2:
        churn_filter = st.multiselect(
            "Filter by Predicted Churn",
            options=["Yes", "No"],
            default=["Yes", "No"],
        )
    with f3:
        st.write("")
        st.write("")
        sort_desc = st.checkbox("Highest risk first", value=True)

    filtered = output_df[
        output_df["risk_tier"].isin(risk_filter) & output_df["predicted_churn"].isin(churn_filter)
    ].copy()

    if sort_desc:
        filtered = filtered.sort_values("churn_probability", ascending=False)

    st.caption(f"Showing {len(filtered):,} of {total_n:,} customers (threshold: {threshold:.2f})")
    st.dataframe(style_predictions(filtered), use_container_width=True, height=420)

    csv_bytes = output_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full Predictions CSV",
        data=csv_bytes,
        file_name="predictions.csv",
        mime="text/csv",
        type="primary",
    )

with tab_raw:
    st.markdown('<div class="section-title">Uploaded CSV Preview</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=420)
