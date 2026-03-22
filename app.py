"""
🛡️ DeepFake Detection System
==============================
Main Streamlit application with login and multi-modal deepfake detection.

Run with:
    streamlit run app.py
"""

import streamlit as st
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import APP_TITLE, APP_ICON, APP_LAYOUT, DEMO_USERS


# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DeepFake Detection System",
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state="expanded",
)


# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: #b8b8d4;
        font-size: 1.1rem;
    }

    /* Login card */
    .login-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        padding: 2.5rem;
        border-radius: 16px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        max-width: 420px;
        margin: 2rem auto;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Feature cards */
    .feature-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.05);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3);
    }
    .feature-icon { font-size: 3rem; margin-bottom: 0.5rem; }
    .feature-title { font-size: 1.2rem; font-weight: 600; color: #e0e0ff; }
    .feature-desc { font-size: 0.9rem; color: #8888aa; margin-top: 0.5rem; }

    /* Status badges */
    .status-real {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: white; padding: 0.5rem 1.5rem; border-radius: 25px;
        font-weight: 600; font-size: 1.2rem; display: inline-block;
    }
    .status-fake {
        background: linear-gradient(135deg, #e74c3c, #c0392b);
        color: white; padding: 0.5rem 1.5rem; border-radius: 25px;
        font-weight: 600; font-size: 1.2rem; display: inline-block;
    }

    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #0f0c29, #302b63);
    }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Animated gradient border */
    .gradient-border {
        position: relative;
        padding: 3px;
        border-radius: 16px;
        background: linear-gradient(45deg, #667eea, #764ba2, #f093fb, #667eea);
        background-size: 400% 400%;
        animation: gradient-shift 4s ease infinite;
    }
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ──────────────────────────────────────────────────────
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = ""


# ─── Authentication ──────────────────────────────────────────────────────────
def login(username, password):
    """Validate credentials against demo users."""
    if username in DEMO_USERS and DEMO_USERS[username] == password:
        st.session_state.authenticated = True
        st.session_state.username = username
        return True
    return False


def logout():
    """Clear authentication state."""
    st.session_state.authenticated = False
    st.session_state.username = ""


# ─── Login Page ──────────────────────────────────────────────────────────────
def show_login_page():
    """Render the login page."""
    st.markdown("""
    <div class="main-header">
        <h1>🛡️ DeepFake Detection System</h1>
        <p>AI-Powered Multi-Modal Deepfake Analysis using CNN</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("### 🔐 Login to Continue")
        st.markdown("---")

        with st.form("login_form"):
            username = st.text_input("👤 Username", placeholder="Enter username")
            password = st.text_input("🔑 Password", type="password", placeholder="Enter password")
            submit = st.form_submit_button("🚀 Login", use_container_width=True)

            if submit:
                if login(username, password):
                    st.success("✅ Login successful! Redirecting...")
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials. Please try again.")

        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #8888aa; font-size: 0.85rem;">
            <b>Demo Credentials:</b><br>
            Username: <code>admin</code> | Password: <code>admin123</code><br>
            Username: <code>user</code> | Password: <code>user123</code>
        </div>
        """, unsafe_allow_html=True)

    # Features section
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ✨ Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🖼️</div>
            <div class="feature-title">Image Detection</div>
            <div class="feature-desc">Detect manipulated faces in images using InceptionResNetV2 with Grad-CAM visualization</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎵</div>
            <div class="feature-title">Audio Detection</div>
            <div class="feature-desc">Identify synthetic voice & cloned audio using MFCC analysis with 1D CNN</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎬</div>
            <div class="feature-title">Video Detection</div>
            <div class="feature-desc">Analyze video sequences using InceptionResNetV2 + LSTM temporal analysis</div>
        </div>
        """, unsafe_allow_html=True)


# ─── Home Page (After Login) ─────────────────────────────────────────────────
def show_home_page():
    """Render the main dashboard after login."""

    # Sidebar
    with st.sidebar:
        st.markdown(f"### 👋 Welcome, **{st.session_state.username}**!")
        st.markdown("---")
        st.markdown("### 📋 Navigation")
        st.markdown("""
        Use the sidebar to navigate to:
        - 🖼️ **Image Detection**
        - 🎵 **Audio Detection**
        - 🎬 **Video Detection**
        """)
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            logout()
            st.rerun()

    # Main content
    st.markdown("""
    <div class="main-header">
        <h1>🛡️ DeepFake Detection System</h1>
        <p>Multi-Modal AI-Powered Deepfake Analysis Dashboard</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🏠 Dashboard")
    st.markdown("Welcome to the DeepFake Detection System. Select a detection mode from the sidebar to get started.")
    st.markdown("---")

    # Quick stats / info cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="🧠 Models", value="3", delta="Image + Audio + Video")
    with col2:
        st.metric(label="🏗️ Architecture", value="CNN", delta="InceptionResNetV2")
    with col3:
        st.metric(label="📊 Input Modes", value="3", delta="Multi-Modal")
    with col4:
        st.metric(label="⚡ Framework", value="TF", delta="TensorFlow/Keras")

    st.markdown("---")

    # Detection options
    st.markdown("### 🎯 Choose a Detection Mode")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🖼️</div>
            <div class="feature-title">Image Detection</div>
            <div class="feature-desc">Upload an image to detect facial manipulation using InceptionResNetV2 CNN with Grad-CAM explainability</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")
        st.page_link("pages/1_Image_Detection.py", label="🖼️ Open Image Detection", use_container_width=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎵</div>
            <div class="feature-title">Audio Detection</div>
            <div class="feature-desc">Upload an audio file to detect AI-generated or cloned voice using MFCC features & 1D CNN</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")
        st.page_link("pages/2_Audio_Detection.py", label="🎵 Open Audio Detection", use_container_width=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎬</div>
            <div class="feature-title">Video Detection</div>
            <div class="feature-desc">Upload a video to analyze frame-by-frame deepfake patterns using InceptionResNetV2 + LSTM</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")
        st.page_link("pages/3_Video_Detection.py", label="🎬 Open Video Detection", use_container_width=True)

    # Architecture section
    st.markdown("---")
    st.markdown("### 🏗️ System Architecture")

    st.markdown("""
    | Component | Model | Features |
    |-----------|-------|----------|
    | 🖼️ **Image Detector** | InceptionResNetV2 (Transfer Learning) | Face detection → Feature extraction → Binary classification |
    | 🎵 **Audio Detector** | 1D CNN | MFCC extraction → Conv1D layers → Classification |
    | 🎬 **Video Detector** | InceptionResNetV2 + LSTM | Frame extraction → Per-frame features → Temporal analysis |
    """)

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #8888aa; padding: 1rem;'>"
        "🛡️ DeepFake Detection System | Built with TensorFlow, Streamlit & OpenCV"
        "</div>",
        unsafe_allow_html=True
    )


# ─── Main App Logic ──────────────────────────────────────────────────────────
if st.session_state.authenticated:
    show_home_page()
else:
    show_login_page()
