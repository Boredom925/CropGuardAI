"""
AI-Based Crop Disease Detection
Streamlit App  |  Model: EfficientNetB3 trained on PlantVillage
"""

import os, json, time
import numpy as np
import streamlit as st
from PIL import Image
import google.generativeai as genai

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CropGuard AI – Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Playfair+Display:wght@700&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

  .hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.8rem;
    color: #1a3d1f;
    margin-bottom: 0.2rem;
  }
  .hero-sub { color: #4a7a50; font-size: 1.1rem; margin-bottom: 2rem; }

  .result-card {
    background: linear-gradient(135deg, #f0faf2 0%, #e8f5eb 100%);
    border: 1.5px solid #5eaa6b;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
  }
  .disease-name {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    color: #1a3d1f;
    margin-bottom: 0.3rem;
  }
  .confidence-pill {
    display: inline-block;
    background: #5eaa6b;
    color: white;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.85rem;
    font-weight: 600;
  }
  .healthy-pill {
    background: #2e7d32;
  }
  .warning-pill {
    background: #e67e22;
  }
  .danger-pill {
    background: #c0392b;
  }

  .metric-box {
    background: white;
    border: 1px solid #d4e9d7;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
  }
  .metric-num { font-size: 2rem; font-weight: 600; color: #2d6a35; }
  .metric-label { font-size: 0.8rem; color: #6b9e72; text-transform: uppercase; letter-spacing: 0.05em; }

  div[data-testid="stFileUploadDropzone"] {
    border: 2px dashed #5eaa6b !important;
    border-radius: 12px !important;
    background: #f7fbf8 !important;
  }

  .stButton > button {
    background: #2d6a35 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.5rem 2rem !important;
  }
  .stButton > button:hover { background: #1a3d1f !important; }

  .ai-response {
    background: #fffef7;
    border-left: 4px solid #5eaa6b;
    border-radius: 0 10px 10px 0;
    padding: 1.2rem 1.5rem;
    margin-top: 1rem;
    line-height: 1.7;
  }

  .top-k-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 12px;
    border-radius: 8px;
    margin: 4px 0;
    background: white;
    border: 1px solid #e0ede2;
  }
  .prob-bar {
    height: 6px;
    border-radius: 3px;
    background: #5eaa6b;
    margin-top: 3px;
  }
</style>
""", unsafe_allow_html=True)


# ── Constants ──────────────────────────────────────────────────────────────
IMG_SIZE    = 224
MODEL_PATH  = "plant_disease_model.h5"
IDX_PATH    = "class_indices.json"
GEMINI_KEY  = os.environ.get("GEMINI_API_KEY", "")

# Disease info database (plant → disease → severity)
DISEASE_INFO = {
    "healthy": {"severity": "none", "emoji": "✅"},
    "default": {"severity": "moderate", "emoji": "⚠️"},
}

SEVERITY_MAP = {
    "Bacterial_spot": "high", "Early_blight": "moderate",
    "Late_blight": "high", "Leaf_Mold": "moderate",
    "Septoria_leaf_spot": "moderate", "Spider_mites": "moderate",
    "Target_Spot": "moderate", "Yellow_Leaf_Curl_Virus": "high",
    "Mosaic_virus": "high", "Leaf_scorch": "moderate",
    "Haunglongbing": "critical", "Black_rot": "high",
    "Cedar_apple_rust": "moderate", "healthy": "none",
}


# ── Load model ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading disease detection model…")
def load_model():
    import tensorflow as tf
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_indices():
    if not os.path.exists(IDX_PATH):
        return {}
    with open(IDX_PATH) as f:
        return json.load(f)   # {str(idx): "class_name"}


def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def parse_class_label(raw: str):
    """Turn 'Tomato___Early_blight' → ('Tomato', 'Early Blight')"""
    parts = raw.replace("___", "___").split("___")
    plant   = parts[0].replace("_", " ") if len(parts) > 0 else "Unknown"
    disease = parts[1].replace("_", " ") if len(parts) > 1 else raw.replace("_", " ")
    return plant, disease


def get_severity(raw_class: str) -> str:
    for k, v in SEVERITY_MAP.items():
        if k.lower() in raw_class.lower():
            return v
    return "moderate"


def get_ai_diagnosis(plant: str, disease: str, confidence: float) -> str:
    """Query Gemini API for treatment advice."""
    if not GEMINI_KEY:
        return "_Configure your GEMINI_API_KEY in Streamlit secrets to enable AI diagnosis._"

    genai.configure(api_key=GEMINI_KEY)
    prompt = (
        f"A plant disease detection AI identified **{disease}** on a **{plant}** plant "
        f"with {confidence:.1f}% confidence.\n\n"
        "Provide a concise agronomic response with these 4 sections using markdown:\n"
        "1. **About the Disease** – brief description (2-3 sentences)\n"
        "2. **Symptoms to Confirm** – 3-4 bullet points\n"
        "3. **Treatment & Management** – organic and chemical options as bullets\n"
        "4. **Prevention** – 3 key preventive measures as bullets\n\n"
        "Keep language clear for farmers. If the plant is healthy, give general care tips."
    )

    try:
        model = genai.GenerativeModel("gemini-1.5-pro")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"_AI diagnosis unavailable: {e}_"


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌿 CropGuard AI")
    st.markdown("---")

    st.markdown("**Model Info**")
    model = load_model()
    idx_map = load_class_indices()

    if model:
        st.success(f"✅ Model loaded  \n{len(idx_map)} disease classes")
    else:
        st.warning("⚠️ Model file not found  \nPlace `plant_disease_model.h5` in the app folder")

    st.markdown("---")
    st.markdown("**Supported Crops**")
    crops = sorted({parse_class_label(v)[0] for v in idx_map.values()}) if idx_map else [
        "Apple", "Blueberry", "Cherry", "Corn", "Grape",
        "Orange", "Peach", "Pepper", "Potato", "Raspberry",
        "Soybean", "Squash", "Strawberry", "Tomato"
    ]
    for crop in crops:
        st.markdown(f"• {crop}")

    st.markdown("---")
    st.markdown("**How to use**")
    st.markdown("""
    1. Upload a clear leaf photo
    2. Click **Analyse**
    3. View disease diagnosis
    4. Read AI treatment plan
    """)
    st.markdown("---")
    st.caption("Powered by EfficientNetB3 + Gemini AI  \nDataset: PlantVillage")


# ── Main UI ────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🌿 CropGuard AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload a leaf image → Detect disease → Get AI treatment advice</div>', unsafe_allow_html=True)

col_stats = st.columns(4)
with col_stats[0]:
    st.markdown('<div class="metric-box"><div class="metric-num">38</div><div class="metric-label">Disease Classes</div></div>', unsafe_allow_html=True)
with col_stats[1]:
    st.markdown('<div class="metric-box"><div class="metric-num">54K</div><div class="metric-label">Training Images</div></div>', unsafe_allow_html=True)
with col_stats[2]:
    st.markdown('<div class="metric-box"><div class="metric-num">14</div><div class="metric-label">Crop Species</div></div>', unsafe_allow_html=True)
with col_stats[3]:
    st.markdown('<div class="metric-box"><div class="metric-num">~97%</div><div class="metric-label">Val Accuracy</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Upload + preview
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("#### 📷 Upload Leaf Image")
    uploaded = st.file_uploader(
        "Drag & drop or click to browse",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    if uploaded:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded image", use_container_width=True)
        analyse_btn = st.button("🔬 Analyse Disease", use_container_width=True)
    else:
        st.info("📂 Supported: JPG, PNG, WEBP")
        analyse_btn = False

    st.markdown("#### 💡 Tips for best results")
    st.markdown("""
    - Use clear, well-lit photos
    - Focus on the affected leaf area
    - Include both healthy and diseased parts
    - Avoid blurry or dark images
    """)

with col_result:
    st.markdown("#### 🧪 Diagnosis Result")

    if uploaded and analyse_btn:
        if not model:
            st.error("Model not loaded. Please add `plant_disease_model.h5` to the app folder.")
        else:
            with st.spinner("Analysing leaf…"):
                arr   = preprocess_image(image)
                preds = model.predict(arr, verbose=0)[0]

            top_k = 5
            top_indices = np.argsort(preds)[::-1][:top_k]
            top_probs   = preds[top_indices]

            best_idx    = top_indices[0]
            best_prob   = float(top_probs[0]) * 100
            raw_class   = idx_map.get(str(best_idx), f"class_{best_idx}")
            plant, disease = parse_class_label(raw_class)
            severity    = get_severity(raw_class)

            is_healthy  = "healthy" in raw_class.lower()
            pill_class  = "healthy-pill" if is_healthy else ("danger-pill" if severity == "critical" else "warning-pill" if severity == "high" else "confidence-pill")
            sev_emoji   = {"none": "✅", "moderate": "⚠️", "high": "🔴", "critical": "🚨"}.get(severity, "⚠️")

            st.markdown(f"""
            <div class="result-card">
              <div style="color:#4a7a50; font-size:0.9rem; margin-bottom:4px;">Detected Plant</div>
              <div class="disease-name">🌱 {plant}</div>
              <div style="margin: 0.5rem 0;">
                <span style="font-size:1.1rem; font-weight:600; color:#1a3d1f;">{sev_emoji} {disease}</span>
              </div>
              <span class="confidence-pill {pill_class}">Confidence: {best_prob:.1f}%</span>
              <span style="margin-left:8px; font-size:0.85rem; color:#6b9e72;">Severity: {severity.upper()}</span>
            </div>
            """, unsafe_allow_html=True)

            # Top-5 predictions
            with st.expander("📊 Top-5 Predictions", expanded=False):
                for i, (idx, prob) in enumerate(zip(top_indices, top_probs)):
                    rc = idx_map.get(str(idx), f"class_{idx}")
                    pl, ds = parse_class_label(rc)
                    pct = float(prob) * 100
                    bar_w = int(pct)
                    st.markdown(f"""
                    <div class="top-k-item">
                      <div>
                        <span style="font-weight:500; font-size:0.9rem;">#{i+1} {pl} – {ds}</span>
                        <div class="prob-bar" style="width:{bar_w}%; opacity:{0.3 + 0.7*(pct/100):.2f}"></div>
                      </div>
                      <span style="font-weight:600; color:#2d6a35; font-size:0.9rem;">{pct:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

            # AI Diagnosis
            st.markdown("#### 🤖 AI Treatment Advice")
            with st.spinner("Generating personalised advice…"):
                advice = get_ai_diagnosis(plant, disease, best_prob)

            st.markdown(f'<div class="ai-response">{advice}</div>', unsafe_allow_html=True)

    elif not uploaded:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#6b9e72; border:1.5px dashed #c4dfc8; border-radius:12px;">
          <div style="font-size:3rem;">🍃</div>
          <div style="margin-top:1rem; font-size:1rem;">Upload a leaf image to begin analysis</div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#9ab89e; font-size:0.85rem;'>"
    "CropGuard AI · Built with Streamlit · Model: EfficientNetB3 · Dataset: PlantVillage<br>"
    "⚠️ For informational use only. Consult an agronomist for critical crop decisions."
    "</div>",
    unsafe_allow_html=True
)
