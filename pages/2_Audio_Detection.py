"""
🎵 Audio Deepfake Detection Page
"""

import os
import sys

import streamlit as st
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import AUDIO_MODEL_PATH
from data.preprocessing import preprocess_audio
from models.audio_detector import predict_audio, load_audio_model
from utils.helpers import format_result, plot_confidence_gauge, plot_mfcc_spectrogram

st.set_page_config(page_title="Audio Detection", page_icon="🎵", layout="wide")

# ─── Auth Check ───────────────────────────────────────────────────────────────
if not st.session_state.get('authenticated', False):
    st.warning("⚠️ Please login from the main page first.")
    st.page_link("app.py", label="🔐 Go to Login", use_container_width=True)
    st.stop()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### 👋 {st.session_state.get('username', 'User')}")
    st.markdown("---")
    st.markdown("### ⚙️ Audio Settings")
    audio_duration = st.slider("⏱️ Analysis Duration (sec)", 1, 10, 5)
    n_mfcc = st.slider("📊 MFCC Coefficients", 13, 80, 40)
    show_spectrogram = st.checkbox("📈 Show MFCC Spectrogram", value=True)
    st.markdown("---")
    st.page_link("app.py", label="🏠 Back to Home", use_container_width=True)

# ─── Main Content ────────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            padding: 1.5rem; border-radius: 12px; text-align: center; margin-bottom: 1.5rem;">
    <h2 style="color: white; margin: 0;">🎵 Audio Deepfake Detection</h2>
    <p style="color: #b8b8d4; margin: 0.5rem 0 0 0;">
        Upload an audio file to detect AI-generated or cloned voice using MFCC + 1D CNN
    </p>
</div>
""", unsafe_allow_html=True)

# File upload
uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=['wav', 'mp3', 'flac', 'ogg', 'm4a'],
    help="Upload an audio file to analyze for deepfake voice"
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🎧 Uploaded Audio")
        st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")
        st.markdown(f"**File:** {uploaded_file.name} | **Size:** {uploaded_file.size / 1024:.1f} KB")

        # Show MFCC spectrogram
        if show_spectrogram:
            st.markdown("### 📈 MFCC Spectrogram")
            try:
                uploaded_file.seek(0)
                fig = plot_mfcc_spectrogram(
                    uploaded_file, sr=22050, duration=audio_duration, n_mfcc=n_mfcc
                )
                st.pyplot(fig)
            except Exception as e:
                st.info(f"Could not generate spectrogram: {e}")

    with col2:
        st.markdown("### 🔬 Analysis Results")

        with st.spinner("🧠 Analyzing audio with 1D CNN..."):
            try:
                # Check if model exists
                if not os.path.exists(AUDIO_MODEL_PATH):
                    st.warning(
                        "⚠️ **Trained model not found.**\n\n"
                        "To use the detector, train the model first:\n"
                        "```bash\n"
                        "python setup_dataset.py --generate-samples\n"
                        "python train.py --mode audio\n"
                        "```\n\n"
                        "Showing preprocessing preview instead:"
                    )

                    # Show that preprocessing works
                    uploaded_file.seek(0)
                    processed = preprocess_audio(
                        uploaded_file, sr=22050, duration=audio_duration, n_mfcc=n_mfcc
                    )
                    st.markdown(f"**MFCC Shape:** `{processed.shape}`")
                    st.markdown(f"Frames: {processed.shape[1]} | Coefficients: {processed.shape[2]}")

                    # Demo result
                    demo_prob = np.random.uniform(0.3, 0.7)
                    st.markdown("---")
                    st.markdown("**Demo Result (random — model not trained):**")
                    fig = plot_confidence_gauge(demo_prob)
                    st.pyplot(fig)
                else:
                    model = load_audio_model(AUDIO_MODEL_PATH)
                    uploaded_file.seek(0)
                    result = predict_audio(uploaded_file, model=model)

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

else:
    st.info("👆 Upload an audio file above to start the analysis.")

    st.markdown("### 📋 How It Works")
    st.markdown("""
    1. **Upload** an audio file (WAV, MP3, FLAC, etc.)
    2. **MFCC Extraction** — 40 Mel-Frequency Cepstral Coefficients are extracted
    3. **1D CNN Analysis** — Convolutional layers detect patterns in frequency features
    4. **Result** — Real/Fake prediction with confidence score and MFCC visualization
    """)

    st.markdown("### 🔍 What are MFCCs?")
    st.markdown("""
    **Mel-Frequency Cepstral Coefficients (MFCCs)** represent the short-term power spectrum
    of audio on the mel scale. They capture the timbral qualities of speech and are widely
    used in speech processing. Deepfake audio often has subtle artifacts in MFCC patterns
    that differ from genuine recordings.
    """)
