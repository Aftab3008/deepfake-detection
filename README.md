# 🛡️ DeepFake Detection System

AI-powered multi-modal deepfake detection using Convolutional Neural Networks (CNN).  
Detects manipulated **images**, **audio**, and **video** content.

## 🏗️ Architecture

| Module | Model | Description |
|--------|-------|-------------|
| Image Detector | InceptionResNetV2 (Transfer Learning) | Face detection → Feature extraction → Binary classification |
| Audio Detector | 1D CNN on MFCC | MFCC extraction → Conv1D layers → Classification |
| Video Detector | InceptionResNetV2 + LSTM | Frame extraction → Per-frame features → Temporal LSTM analysis |

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup Dataset
```bash
# Create directory structure + generate synthetic test data
python setup_dataset.py --generate-samples
```

### 3. Train Models
```bash
python train.py --mode image    # Train image detector
python train.py --mode audio    # Train audio detector
python train.py --mode video    # Train video detector
python train.py --mode all      # Train all detectors
```

### 4. Run the Web Application
```bash
streamlit run app.py
```

**Demo Credentials:**  
- Username: `admin` | Password: `admin123`
- Username: `user` | Password: `user123`

## 📁 Project Structure

```
deepfake-project/
├── app.py                      # Streamlit main app (login + dashboard)
├── train.py                    # CLI training script
├── setup_dataset.py            # Dataset setup & sample generation
├── config.py                   # Central configuration
├── requirements.txt            # Python dependencies
├── pages/
│   ├── 1_Image_Detection.py    # Image analysis page
│   ├── 2_Audio_Detection.py    # Audio analysis page
│   └── 3_Video_Detection.py    # Video analysis page
├── models/
│   ├── image_detector.py       # InceptionResNetV2 classifier
│   ├── audio_detector.py       # 1D CNN + MFCC classifier
│   └── video_detector.py       # InceptionResNetV2 + LSTM
├── data/
│   └── preprocessing.py        # Image/audio/video preprocessing
├── utils/
│   └── helpers.py              # Grad-CAM, metrics, visualizations
├── saved_models/               # Trained model weights (.h5)
├── dataset/                    # Training data (real/ & fake/)
└── .streamlit/config.toml      # Streamlit theme config
```

## 🔧 Technologies Used

- **Python 3.8+**
- **TensorFlow / Keras** — Deep learning framework
- **OpenCV** — Image & video processing
- **Librosa** — Audio feature extraction
- **Streamlit** — Web application UI
- **scikit-learn** — Metrics & evaluation
- **NumPy / Pandas** — Data handling
- **Matplotlib / Seaborn** — Visualization

## 📊 Datasets

| Dataset | Type | URL |
|---------|------|-----|
| FaceForensics++ | Video | [GitHub](https://github.com/ondyari/FaceForensics) |
| Kaggle DFDC | Video | [Kaggle](https://www.kaggle.com/c/deepfake-detection-challenge) |
| Celeb-DF | Video | [GitHub](https://github.com/yuezunli/celeb-deepfakeforensics) |
| ASVspoof | Audio | [Website](https://www.asvspoof.org/) |

## 📜 License

This project is developed for academic purposes as part of a B.Tech Major Project.
