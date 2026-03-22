"""
🖼️ Image Deepfake Detection Page
"""

import os
import sys

import streamlit as st
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import IMAGE_MODEL_PATH
from data.preprocessing import preprocess_image
from models.image_detector import predict_image, load_image_model
from utils.helpers import (
    format_result, plot_confidence_gauge,
    generate_gradcam, overlay_gradcam
)

st.set_page_config(page_title="Image Detection", page_icon="🖼️", layout="wide")

# ─── Auth Check ───────────────────────────────────────────────────────────────
if not st.session_state.get('authenticated', False):
    st.warning("⚠️ Please login from the main page first.")
    st.page_link("app.py", label="🔐 Go to Login", use_container_width=True)
    st.stop()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### 👋 {st.session_state.get('username', 'User')}")
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    detect_face = st.checkbox("🔍 Face Detection", value=True,
                              help="Detect and crop face before analysis")
    show_gradcam = st.checkbox("🔥 Show Grad-CAM", value=True,
                               help="Visualize model attention heatmap")
    confidence_threshold = st.slider("📊 Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    st.markdown("---")
    st.page_link("app.py", label="🏠 Back to Home", use_container_width=True)

# ─── Main Content ────────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            padding: 1.5rem; border-radius: 12px; text-align: center; margin-bottom: 1.5rem;">
    <h2 style="color: white; margin: 0;">🖼️ Image Deepfake Detection</h2>
    <p style="color: #b8b8d4; margin: 0.5rem 0 0 0;">
        Upload an image to detect facial manipulation using InceptionResNetV2 CNN
    </p>
</div>
""", unsafe_allow_html=True)

# File upload
uploaded_file = st.file_uploader(
    "Choose an image file",
    type=['jpg', 'jpeg', 'png', 'bmp', 'webp'],
    help="Upload a face image to analyze for deepfake manipulation"
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📷 Uploaded Image")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
        st.markdown(f"**File:** {uploaded_file.name} | **Size:** {uploaded_file.size / 1024:.1f} KB")

    with col2:
        st.markdown("### 🔬 Analysis Results")

        with st.spinner("🧠 Analyzing image with InceptionResNetV2..."):
            try:
                # Check if model exists
                if not os.path.exists(IMAGE_MODEL_PATH):
                    st.warning(
                        "⚠️ **Trained model not found.**\n\n"
                        "To use the detector, train the model first:\n"
                        "```bash\n"
                        "python setup_dataset.py --generate-samples\n"
                        "python train.py --mode image\n"
                        "```\n\n"
                        "Showing preprocessing preview instead:"
                    )

                    # Still show preprocessing works
                    uploaded_file.seek(0)
                    processed = preprocess_image(uploaded_file, detect_face=detect_face)
                    st.image(processed[0], caption="Preprocessed (299×299)", use_container_width=True)

                    # Show a demo result
                    demo_prob = np.random.uniform(0.3, 0.7)
                    st.markdown("---")
                    st.markdown("**Demo Result (random — model not trained):**")
                    fig = plot_confidence_gauge(demo_prob)
                    st.pyplot(fig)
                else:
                    # Load model and predict
                    model = load_image_model(IMAGE_MODEL_PATH)
                    uploaded_file.seek(0)
                    result = predict_image(uploaded_file, model=model)

                    # Format and display
                    formatted = format_result(result)

                    if result['label'] == 'FAKE':
                        st.markdown(
                            f'<div class="status-fake">{formatted["display_text"]}</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="status-real">{formatted["display_text"]}</div>',
                            unsafe_allow_html=True
                        )

                    st.markdown("")

                    # Confidence gauge
                    fig = plot_confidence_gauge(result['fake_probability'])
                    st.pyplot(fig)

                    # Detailed scores
                    st.markdown("#### 📊 Detailed Scores")
                    score_col1, score_col2 = st.columns(2)
                    with score_col1:
                        st.metric("Real Probability", f"{result['real_probability']:.2%}")
                    with score_col2:
                        st.metric("Fake Probability", f"{result['fake_probability']:.2%}")

                    # Grad-CAM
                    if show_gradcam:
                        st.markdown("#### 🔥 Grad-CAM Attention Map")
                        try:
                            uploaded_file.seek(0)
                            processed = preprocess_image(uploaded_file, detect_face=detect_face)
                            heatmap = generate_gradcam(model, processed)
                            overlay = overlay_gradcam(processed[0], heatmap)
                            st.image(overlay, caption="Model Attention Heatmap",
                                     use_container_width=True)
                        except Exception as e:
                            st.info(f"Grad-CAM unavailable: {e}")

            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)

else:
    # Placeholder
    st.info("👆 Upload an image above to start the analysis.")

    st.markdown("### 📋 How It Works")
    st.markdown("""
    1. **Upload** a face image (JPG, PNG, etc.)
    2. **Face Detection** — The system detects and crops the face using Haar cascade
    3. **Preprocessing** — Image is resized to 299×299 and normalized
    4. **CNN Analysis** — InceptionResNetV2 extracts deep features for classification
    5. **Result** — Real/Fake prediction with confidence score and Grad-CAM heatmap
    """)
