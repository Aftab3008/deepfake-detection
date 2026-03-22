"""
🎬 Video Deepfake Detection Page
"""

import os
import sys
import tempfile

import streamlit as st
import cv2
import numpy as np
from PIL import Image as PILImage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import VIDEO_MODEL_PATH
from data.preprocessing import preprocess_video, extract_frames
from models.video_detector import predict_video, load_video_model
from utils.helpers import format_result, plot_confidence_gauge

st.set_page_config(page_title="Video Detection", page_icon="🎬", layout="wide")

# ─── Auth Check ───────────────────────────────────────────────────────────────
if not st.session_state.get('authenticated', False):
    st.warning("⚠️ Please login from the main page first.")
    st.page_link("app.py", label="🔐 Go to Login", use_container_width=True)
    st.stop()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### 👋 {st.session_state.get('username', 'User')}")
    st.markdown("---")
    st.markdown("### ⚙️ Video Settings")
    num_frames = st.slider("🎞️ Frames to Analyze", 5, 40, 20)
    detect_face = st.checkbox("🔍 Face Detection", value=True)
    show_frames = st.checkbox("📸 Show Extracted Frames", value=True)
    st.markdown("---")
    st.page_link("app.py", label="🏠 Back to Home", use_container_width=True)

# ─── Main Content ────────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            padding: 1.5rem; border-radius: 12px; text-align: center; margin-bottom: 1.5rem;">
    <h2 style="color: white; margin: 0;">🎬 Video Deepfake Detection</h2>
    <p style="color: #b8b8d4; margin: 0.5rem 0 0 0;">
        Upload a video to analyze frame-by-frame using InceptionResNetV2 + LSTM
    </p>
</div>
""", unsafe_allow_html=True)

# File upload
uploaded_file = st.file_uploader(
    "Choose a video file",
    type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
    help="Upload a video file to analyze for deepfake manipulation"
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🎥 Uploaded Video")
        st.video(uploaded_file)
        st.markdown(f"**File:** {uploaded_file.name} | **Size:** {uploaded_file.size / (1024*1024):.2f} MB")

    with col2:
        st.markdown("### 🔬 Analysis Results")

        with st.spinner("🧠 Analyzing video with InceptionResNetV2+LSTM..."):
            try:
                # Check if model exists
                if not os.path.exists(VIDEO_MODEL_PATH):
                    st.warning(
                        "⚠️ **Trained model not found.**\n\n"
                        "To use the detector, train the model first:\n"
                        "```bash\n"
                        "python setup_dataset.py --generate-samples\n"
                        "python train.py --mode video\n"
                        "```\n\n"
                        "Showing preprocessing preview instead:"
                    )

                    # Show that preprocessing works
                    uploaded_file.seek(0)
                    processed = preprocess_video(
                        uploaded_file, num_frames=num_frames, detect_face=detect_face
                    )
                    st.markdown(f"**Preprocessed Shape:** `{processed.shape}`")
                    st.markdown(f"Frames: {processed.shape[1]} | Resolution: {processed.shape[2]}×{processed.shape[3]}")

                    # Demo result
                    demo_prob = np.random.uniform(0.3, 0.7)
                    st.markdown("---")
                    st.markdown("**Demo Result (random — model not trained):**")
                    fig = plot_confidence_gauge(demo_prob)
                    st.pyplot(fig)
                else:
                    model = load_video_model(VIDEO_MODEL_PATH)
                    uploaded_file.seek(0)
                    result = predict_video(uploaded_file, model=model)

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

            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)

    # Show extracted frames
    if show_frames:
        st.markdown("---")
        st.markdown("### 📸 Extracted Frames Preview")

        try:
            uploaded_file.seek(0)

            # Save to temp file for frame extraction
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            frames = extract_frames(tmp_path, num_frames=min(num_frames, 10))
            os.unlink(tmp_path)

            # Display frames in a grid
            cols = st.columns(5)
            for i, frame in enumerate(frames[:10]):
                with cols[i % 5]:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st.image(frame_rgb, caption=f"Frame {i+1}", use_container_width=True)

        except Exception as e:
            st.info(f"Could not extract frames: {e}")

else:
    st.info("👆 Upload a video file above to start the analysis.")

    st.markdown("### 📋 How It Works")
    st.markdown("""
    1. **Upload** a video file (MP4, AVI, MOV, etc.)
    2. **Frame Extraction** — 20 evenly-spaced frames are sampled from the video
    3. **Face Detection** — Faces are detected and cropped in each frame using Haar cascade
    4. **Feature Extraction** — InceptionResNetV2 extracts visual features per frame
    5. **Temporal Analysis** — LSTM network analyzes patterns across the frame sequence
    6. **Result** — Real/Fake prediction with confidence score
    """)

    st.markdown("### 🧠 Why LSTM?")
    st.markdown("""
    **Long Short-Term Memory (LSTM)** networks are ideal for video analysis because
    deepfakes often have **temporal inconsistencies** — flickering, unnatural transitions,
    or slight misalignments between consecutive frames. The LSTM captures these sequential
    patterns that single-frame analysis would miss.
    """)
