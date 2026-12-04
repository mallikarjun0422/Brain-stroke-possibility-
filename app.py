"""
NeuroGuard - Brain Stroke Risk Predictor
Streamlit front-end for the KNN model trained in MLProject1.ipynb

Run:  streamlit run app.py
Needs model_prod_brain_stroke.pkl in the same folder as this file.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroGuard | Brain Stroke Risk Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "model_prod_brain_stroke.pkl"

# ----------------------------------------------------------------------------
# MinMaxScaler constants
# The notebook trained the KNN on MinMax-scaled age / glucose / BMI but the
# scaler itself was NOT saved in the pickle (only model, OHE and LE were).
# These min/max values were recovered from the notebook's raw-vs-scaled
# training outputs (fit error ~1e-7), so the scaling is identical.
# ----------------------------------------------------------------------------
SCALER_RANGES = {
    "age": (0.24, 82.0),
    "avg_glucose_level": (55.12, 271.74),
    "bmi": (14.1, 48.9),
}

# ----------------------------------------------------------------------------
# Custom CSS
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }

:root {
    --bg1: #0b1020;
    --bg2: #141a33;
    --card: rgba(255, 255, 255, 0.055);
    --card-border: rgba(255, 255, 255, 0.11);
    --text: #e8ecff;
    --muted: #9aa4c7;
    --accent: #7c5cff;
    --accent2: #00d4ff;
    --good: #22d3a0;
    --warn: #ffb547;
    --bad: #ff5c7a;
}

html, body, [class*="css"], .stApp {
    font-family: 'Poppins', sans-serif !important;
}

/* ---------- App background ---------- */
.stApp {
    background:
        radial-gradient(900px 500px at 10% -10%, rgba(124, 92, 255, 0.28), transparent 60%),
        radial-gradient(800px 500px at 100% 0%, rgba(0, 212, 255, 0.18), transparent 55%),
        linear-gradient(160deg, var(--bg1), var(--bg2));
    color: var(--text);
}
.stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp div {
    color: var(--text);
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px; }

/* ---------- Hero ---------- */
.hero {
    position: relative;
    padding: 2.2rem 2.4rem;
    border-radius: 24px;
    background: linear-gradient(120deg, rgba(124, 92, 255, 0.35), rgba(0, 212, 255, 0.18));
    border: 1px solid var(--card-border);
    backdrop-filter: blur(14px);
    overflow: hidden;
    margin-bottom: 1.6rem;
    animation: fadeUp 0.7s ease both;
}
.hero::after {
    content: "";
    position: absolute; right: -60px; top: -60px;
    width: 260px; height: 260px; border-radius: 50%;
    background: radial-gradient(circle, rgba(255, 255, 255, 0.18), transparent 70%);
    animation: float 6s ease-in-out infinite;
}
.hero h1 {
    margin: 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -0.5px;
    background: linear-gradient(90deg, #ffffff, #b9c8ff 60%, #7ce7ff);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { margin: 0.5rem 0 0; color: var(--muted); font-size: 1rem; max-width: 640px; }
.badge {
    display: inline-block; margin-bottom: 0.9rem; padding: 0.28rem 0.8rem;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 1px; text-transform: uppercase;
    border-radius: 999px; background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
}

/* ---------- Glass card (the form) ---------- */
div[data-testid="stForm"] {
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 22px;
    padding: 1.6rem 1.6rem 1.2rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
    animation: fadeUp 0.8s ease both;
}
.section-title {
    display: flex; align-items: center; gap: 0.6rem;
    font-weight: 600; font-size: 1.02rem; margin: 0.4rem 0 0.7rem;
}
.section-title .dot {
    width: 30px; height: 30px; border-radius: 10px; display: grid; place-items: center;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    box-shadow: 0 6px 18px rgba(124, 92, 255, 0.45);
    font-size: 0.95rem;
}
.divider { height: 1px; margin: 1rem 0; background: linear-gradient(90deg, transparent, var(--card-border), transparent); }

/* ---------- Widgets ---------- */
div[data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-size: 0.86rem; font-weight: 500; }

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 12px !important;
    transition: all 0.2s ease;
}
div[data-baseweb="select"] > div:hover { border-color: var(--accent) !important; }

/* Radio as pill buttons */
div[role="radiogroup"] { gap: 0.5rem; }
div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--card-border);
    padding: 0.38rem 0.95rem;
    border-radius: 999px;
    transition: all 0.2s ease;
    cursor: pointer;
}
div[role="radiogroup"] > label:hover {
    transform: translateY(-2px);
    border-color: var(--accent);
    background: rgba(124, 92, 255, 0.18);
}
div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, var(--accent), #5b8cff);
    border-color: transparent;
    box-shadow: 0 8px 20px rgba(124, 92, 255, 0.4);
}
div[role="radiogroup"] > label > div:first-child { display: none; }  /* hide radio circle */
div[role="radiogroup"] > label p { font-size: 0.88rem; margin: 0; }

/* Slider */
div[data-testid="stSlider"] div[role="slider"] {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    box-shadow: 0 0 0 5px rgba(124, 92, 255, 0.25);
}
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--muted) !important; }

/* Toggle */
label[data-baseweb="checkbox"] span { color: var(--text) !important; }

/* ---------- Submit button ---------- */
div[data-testid="stFormSubmitButton"] button,
div.stButton > button {
    width: 100%;
    margin-top: 0.4rem;
    padding: 0.85rem 1rem;
    font-size: 1.02rem; font-weight: 600; letter-spacing: 0.3px;
    color: #fff !important;
    border: none; border-radius: 14px;
    background: linear-gradient(120deg, var(--accent), #4f8cff, var(--accent2));
    background-size: 200% 200%;
    animation: shimmer 6s ease infinite;
    box-shadow: 0 12px 30px rgba(92, 120, 255, 0.45);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stFormSubmitButton"] button:hover,
div.stButton > button:hover {
    transform: translateY(-3px) scale(1.01);
    box-shadow: 0 18px 38px rgba(92, 120, 255, 0.6);
}
div[data-testid="stFormSubmitButton"] button:active { transform: scale(0.98); }

/* ---------- Result panel ---------- */
.result-card {
    background: var(--card);
    border: 1px solid var(--card-border);
    border-radius: 22px;
    padding: 1.8rem 1.6rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
    text-align: center;
    animation: fadeUp 0.7s ease both;
}
.result-card.low  { border-top: 4px solid var(--good); }
.result-card.mid  { border-top: 4px solid var(--warn); }
.result-card.high { border-top: 4px solid var(--bad); }
.result-card.idle { border-top: 4px solid var(--accent); }

.ring {
    --p: 0; --c: var(--accent);
    width: 190px; height: 190px; margin: 0.4rem auto 1.1rem;
    border-radius: 50%;
    background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(255, 255, 255, 0.08) 0);
    display: grid; place-items: center;
    animation: fill 1.4s cubic-bezier(.2,.8,.2,1) both;
    box-shadow: 0 0 40px color-mix(in srgb, var(--c) 35%, transparent);
}
.ring-inner {
    width: 150px; height: 150px; border-radius: 50%;
    background: #10162c;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.ring-val { font-size: 2.3rem; font-weight: 800; line-height: 1; }
.ring-lab { font-size: 0.72rem; color: var(--muted) !important; letter-spacing: 1.2px; text-transform: uppercase; margin-top: 0.3rem; }

.verdict { font-size: 1.35rem; font-weight: 700; margin: 0.2rem 0; }
.verdict.low  { color: var(--good) !important; }
.verdict.mid  { color: var(--warn) !important; }
.verdict.high { color: var(--bad) !important; }
.verdict-sub { color: var(--muted) !important; font-size: 0.9rem; margin-bottom: 1rem; }

.votes { display: flex; justify-content: center; gap: 0.5rem; margin: 0.6rem 0 0.3rem; }
.vote {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
    font-size: 1rem; background: rgba(255, 255, 255, 0.07); border: 1px solid var(--card-border);
    animation: pop 0.5s ease both;
}
.vote.on { background: rgba(255, 92, 122, 0.25); border-color: var(--bad); }
.vote.off { background: rgba(34, 211, 160, 0.18); border-color: var(--good); }
.votes-cap { color: var(--muted) !important; font-size: 0.78rem; }

.chips { display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center; margin-top: 0.9rem; }
.chip {
    padding: 0.35rem 0.8rem; border-radius: 999px; font-size: 0.78rem; font-weight: 500;
    background: rgba(255, 181, 71, 0.14); border: 1px solid rgba(255, 181, 71, 0.5);
    animation: fadeUp 0.6s ease both;
}
.chip.ok { background: rgba(34, 211, 160, 0.14); border-color: rgba(34, 211, 160, 0.5); }

.idle-icon { font-size: 3.4rem; animation: float 4s ease-in-out infinite; }
.idle h3 { margin: 0.5rem 0 0.3rem; }
.idle p { color: var(--muted) !important; font-size: 0.92rem; }

.tips {
    margin-top: 1.1rem; padding: 1rem 1.2rem; text-align: left; border-radius: 16px;
    background: rgba(255, 255, 255, 0.05); border: 1px solid var(--card-border);
    font-size: 0.85rem; color: var(--muted);
}
.tips b { color: var(--text); }

.disclaimer {
    margin-top: 1.4rem; padding: 0.9rem 1.1rem; border-radius: 14px;
    background: rgba(255, 92, 122, 0.09); border: 1px solid rgba(255, 92, 122, 0.35);
    font-size: 0.8rem; color: var(--muted);
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: rgba(10, 14, 30, 0.85);
    border-right: 1px solid var(--card-border);
    backdrop-filter: blur(12px);
}
.side-card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 16px; padding: 1rem 1.1rem; margin-bottom: 0.9rem; font-size: 0.85rem;
}
.side-card h4 { margin: 0 0 0.5rem; font-size: 0.95rem; }
.stat { display: flex; justify-content: space-between; padding: 0.25rem 0; color: var(--muted); }
.stat b { color: var(--text); }

/* ---------- Animations ---------- */
@keyframes fadeUp { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: translateY(0); } }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-12px); } }
@keyframes shimmer { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes fill { from { --p: 0; } }
@keyframes pop { 0% { transform: scale(0.4); opacity: 0; } 100% { transform: scale(1); opacity: 1; } }

@media (max-width: 700px) {
    .hero { padding: 1.4rem; }
    .hero h1 { font-size: 1.7rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Model loading & prediction
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["OHE"], bundle["LE"]


def build_features(inputs: dict, ohe) -> pd.DataFrame:
    """Reproduce the notebook preprocessing exactly:
    MinMax(age, glucose, bmi) + OneHot(categoricals) + passthrough(hypertension, heart_disease)
    """
    num = pd.DataFrame(
        {
            col: [(inputs[col] - lo) / (hi - lo)]
            for col, (lo, hi) in SCALER_RANGES.items()
        }
    )
    cat_cols = list(ohe.feature_names_in_)
    cat = ohe.transform(pd.DataFrame({c: [inputs[c]] for c in cat_cols}))
    cat = pd.DataFrame(cat, columns=ohe.get_feature_names_out())
    passthrough = pd.DataFrame(
        {
            "hypertension": [inputs["hypertension"]],
            "heart_disease": [inputs["heart_disease"]],
        }
    )
    return pd.concat([num, cat, passthrough], axis=1)


def predict(inputs: dict):
    model, ohe, le = load_artifacts()
    X = build_features(inputs, ohe)
    X = X[list(model.feature_names_in_)]  # guarantee training column order
    label = int(le.inverse_transform(model.predict(X))[0])
    proba = float(model.predict_proba(X)[0][list(model.classes_).index(1)])
    return label, proba, model.n_neighbors


def risk_flags(i: dict):
    """Simple, well-known stroke risk factors for the user's inputs (informational)."""
    flags = []
    if i["age"] >= 55:
        flags.append("Age 55+")
    if i["avg_glucose_level"] >= 140:
        flags.append("High glucose")
    if i["bmi"] >= 30:
        flags.append("BMI in obese range")
    elif i["bmi"] < 18.5:
        flags.append("BMI underweight")
    if i["hypertension"]:
        flags.append("Hypertension")
    if i["heart_disease"]:
        flags.append("Heart disease")
    if i["smoking_status"] == "smokes":
        flags.append("Current smoker")
    return flags


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
<div class="side-card">
<h4>🧠 About the model</h4>
<div class="stat"><span>Algorithm</span><b>K-Nearest Neighbours</b></div>
<div class="stat"><span>Neighbours (k)</span><b>5</b></div>
<div class="stat"><span>Training records</span><b>3,486</b></div>
<div class="stat"><span>Test accuracy</span><b>94.5%</b></div>
<div class="stat"><span>Inputs</span><b>10 features</b></div>
</div>
<div class="side-card">
<h4>⚙️ How it works</h4>
Your inputs are scaled and encoded exactly like the training data. The model then
looks at the <b>5 most similar patient profiles</b> and reports how many of them had a stroke.
</div>
<div class="side-card">
<h4>⚠️ Please note</h4>
Stroke cases are rare in the dataset (~5%), so overall accuracy mostly reflects the
non-stroke majority. Treat the result as an educational estimate only.
</div>
""",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
<span class="badge">AI-powered health screening</span>
<h1>NeuroGuard · Brain Stroke Risk Predictor</h1>
<p>Enter a few health and lifestyle details to see how similar patient profiles
in the dataset fared. Fast, private, and runs entirely on your machine.</p>
</div>
""",
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found: `{MODEL_PATH.name}`. "
        "Place it in the same folder as app.py and rerun."
    )
    st.stop()

# ----------------------------------------------------------------------------
# Layout: form (left) | result (right)
# ----------------------------------------------------------------------------
left, right = st.columns([1.25, 1], gap="large")

with left:
    with st.form("stroke_form"):
        st.markdown(
            '<div class="section-title"><span class="dot">👤</span>Personal details</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        gender = c1.radio("Gender", ["Male", "Female"], horizontal=True)
        married = c2.radio("Ever married?", ["Yes", "No"], horizontal=True)
        age = st.slider("Age (years)", 1, 82, 45)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title"><span class="dot">❤️</span>Health metrics</div>',
            unsafe_allow_html=True,
        )
        glucose = st.slider("Average glucose level (mg/dL)", 55.0, 272.0, 105.0, 0.5)
        bmi = st.slider("Body Mass Index (BMI)", 14.0, 49.0, 26.0, 0.1)
        t1, t2 = st.columns(2)
        hypertension = t1.toggle("Hypertension")
        heart_disease = t2.toggle("Heart disease")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title"><span class="dot">🌿</span>Lifestyle</div>',
            unsafe_allow_html=True,
        )
        work_map = {
            "Private": "Private",
            "Self-employed": "Self-employed",
            "Government job": "Govt_job",
            "Child / student": "children",
        }
        smoke_map = {
            "Never smoked": "never smoked",
            "Formerly smoked": "formerly smoked",
            "Smokes": "smokes",
            "Unknown": "Unknown",
        }
        s1, s2 = st.columns(2)
        work_label = s1.selectbox("Work type", list(work_map))
        residence = s2.radio("Residence", ["Urban", "Rural"], horizontal=True)
        smoke_label = st.radio("Smoking status", list(smoke_map), horizontal=True)

        submitted = st.form_submit_button("🔍  Analyse stroke risk")

if submitted:
    user_inputs = {
        "age": float(age),
        "avg_glucose_level": float(glucose),
        "bmi": float(bmi),
        "gender": gender,
        "ever_married": married,
        "work_type": work_map[work_label],
        "residence_type": residence,
        "smoking_status": smoke_map[smoke_label],
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
    }
    try:
        label, proba, k = predict(user_inputs)
        st.session_state["result"] = {
            "label": label,
            "proba": proba,
            "k": k,
            "flags": risk_flags(user_inputs),
        }
    except Exception as exc:  # show a friendly error instead of a stack trace
        st.session_state["result"] = None
        with right:
            st.error(f"Prediction failed: {exc}")

with right:
    res = st.session_state.get("result")

    if not res:
        st.markdown(
            """
<div class="result-card idle">
<div class="idle-icon">🩺</div>
<h3>Ready when you are</h3>
<p>Fill in the form and press <b>Analyse stroke risk</b>.<br>Your result will appear here.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        pct = round(res["proba"] * 100)
        k = res["k"]
        positives = round(res["proba"] * k)

        if res["proba"] < 0.2:
            tone, color, verdict, sub = (
                "low",
                "var(--good)",
                "Low risk",
                "None of the most similar profiles had a stroke.",
            )
        elif res["proba"] < 0.4:
            tone, color, verdict, sub = (
                "mid",
                "var(--warn)",
                "Moderate risk",
                "A small share of similar profiles had a stroke.",
            )
        else:
            tone, color, verdict, sub = (
                "high",
                "var(--bad)",
                "Elevated risk",
                "Several similar profiles had a stroke.",
            )

        votes_html = "".join(
            f'<div class="vote {"on" if n < positives else "off"}" '
            f'style="animation-delay:{n * 0.08}s">{"⚠" if n < positives else "✓"}</div>'
            for n in range(k)
        )
        if res["flags"]:
            chips_html = "".join(
                f'<span class="chip" style="animation-delay:{n * 0.07}s">{f}</span>'
                for n, f in enumerate(res["flags"])
            )
        else:
            chips_html = '<span class="chip ok">No major risk factors flagged</span>'

        st.markdown(
            f"""
<div class="result-card {tone}">
<div class="ring" style="--p:{pct}; --c:{color};">
<div class="ring-inner"><span class="ring-val">{pct}%</span><span class="ring-lab">risk score</span></div>
</div>
<div class="verdict {tone}">{verdict}</div>
<div class="verdict-sub">{sub}</div>
<div class="votes">{votes_html}</div>
<div class="votes-cap">{positives} of {k} nearest similar profiles had a stroke</div>
<div class="divider"></div>
<div class="votes-cap" style="margin-bottom:0.4rem">Risk-factor flags</div>
<div class="chips">{chips_html}</div>
<div class="tips">
<b>Healthy-habit reminders</b><br>
• Keep blood pressure and blood sugar in check<br>
• Stay active and maintain a healthy weight<br>
• Avoid smoking and limit alcohol<br>
• Know the signs: face drooping, arm weakness, speech difficulty - <b>act FAST</b>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div class="disclaimer">
<b>Medical disclaimer:</b> This tool is a student machine-learning project for education only.
It is not a medical device and does not provide a diagnosis. Please consult a qualified
doctor for any health concern.
</div>
""",
        unsafe_allow_html=True,
    )
