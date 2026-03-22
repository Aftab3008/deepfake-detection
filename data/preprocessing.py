"""
Data Preprocessing Pipelines
==============================
Image, audio, and video preprocessing for deepfake detection models.
"""

import os
import io
import tempfile
import logging

import cv2
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _get_face_cascade():
    """Load OpenCV Haar cascade for face detection."""
    # Try OpenCV's bundled cascade first
    cascade_paths = [
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
        os.path.join(os.path.dirname(__file__), "..", "utils", "haarcascade_frontalface_default.xml"),
    ]
    for path in cascade_paths:
        if os.path.exists(path):
            return cv2.CascadeClassifier(path)
    logger.warning("Haar cascade not found — using full image instead of face crop.")
    return None


def _detect_and_crop_face(image, target_size=(299, 299)):
    """
    Detect the largest face in an image and crop it.
    Falls back to the full image if no face is found.
    """
    cascade = _get_face_cascade()
    if cascade is None:
        return cv2.resize(image, target_size)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return cv2.resize(image, target_size)

    # Pick the largest face
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces[0]

    # Add margin
    margin = int(0.2 * max(w, h))
    y1 = max(0, y - margin)
    y2 = min(image.shape[0], y + h + margin)
    x1 = max(0, x - margin)
    x2 = min(image.shape[1], x + w + margin)

    face_crop = image[y1:y2, x1:x2]
    return cv2.resize(face_crop, target_size)


# ─── Image Preprocessing ─────────────────────────────────────────────────────

def preprocess_image(image_input, target_size=(299, 299), detect_face=True):
    """
    Preprocess an image for the InceptionResNetV2-based detector.

    Args:
        image_input: file path (str), numpy array (BGR), or file-like object
        target_size: (width, height) tuple
        detect_face: whether to run face detection and crop

    Returns:
        numpy array of shape (1, H, W, 3) normalized to [0, 1]
    """
    if isinstance(image_input, str):
        image = cv2.imread(image_input)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_input}")
    elif isinstance(image_input, np.ndarray):
        image = image_input.copy()
    else:
        # File-like object (e.g., Streamlit UploadedFile)
        file_bytes = np.frombuffer(image_input.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode uploaded image.")

    if detect_face:
        image = _detect_and_crop_face(image, target_size)
    else:
        image = cv2.resize(image, target_size)

    # Convert BGR → RGB, normalize to [0, 1]
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0

    return np.expand_dims(image, axis=0)


def load_image_dataset(dataset_dir, target_size=(299, 299)):
    """
    Load images from dataset_dir/real/ and dataset_dir/fake/ folders.

    Returns:
        X: numpy array of shape (N, H, W, 3)
        y: numpy array of labels (0=real, 1=fake)
    """
    images = []
    labels = []

    for label_name, label_val in [("real", 0), ("fake", 1)]:
        folder = os.path.join(dataset_dir, label_name)
        if not os.path.isdir(folder):
            logger.warning(f"Directory not found: {folder}")
            continue

        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            try:
                img = preprocess_image(fpath, target_size, detect_face=True)
                images.append(img[0])
                labels.append(label_val)
            except Exception as e:
                logger.warning(f"Skipping {fpath}: {e}")

    return np.array(images), np.array(labels)


# ─── Audio Preprocessing ─────────────────────────────────────────────────────

def preprocess_audio(audio_input, sr=22050, duration=5, n_mfcc=40):
    """
    Preprocess an audio file by extracting MFCC features.

    Args:
        audio_input: file path (str) or file-like object
        sr: sample rate
        duration: target duration in seconds (pad/truncate)
        n_mfcc: number of MFCC coefficients

    Returns:
        numpy array of shape (1, n_frames, n_mfcc) for 1D CNN input
    """
    if isinstance(audio_input, str):
        y, _ = librosa.load(audio_input, sr=sr, duration=duration)
    else:
        # File-like object
        audio_input.seek(0)
        y, orig_sr = sf.read(io.BytesIO(audio_input.read()))
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)  # Convert stereo to mono
        if orig_sr != sr:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
        # Pad or truncate
        target_length = sr * duration
        if len(y) > target_length:
            y = y[:target_length]
        else:
            y = np.pad(y, (0, max(0, target_length - len(y))))

    # Ensure consistent length
    target_length = sr * duration
    if len(y) > target_length:
        y = y[:target_length]
    elif len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))

    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfccs = mfccs.T  # Shape: (n_frames, n_mfcc)

    return np.expand_dims(mfccs, axis=0)


def load_audio_dataset(dataset_dir, sr=22050, duration=5, n_mfcc=40):
    """
    Load audio files from dataset_dir/real/ and dataset_dir/fake/ folders.

    Returns:
        X: numpy array of shape (N, n_frames, n_mfcc)
        y: numpy array of labels (0=real, 1=fake)
    """
    features = []
    labels = []

    for label_name, label_val in [("real", 0), ("fake", 1)]:
        folder = os.path.join(dataset_dir, label_name)
        if not os.path.isdir(folder):
            logger.warning(f"Directory not found: {folder}")
            continue

        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            try:
                mfcc = preprocess_audio(fpath, sr, duration, n_mfcc)
                features.append(mfcc[0])
                labels.append(label_val)
            except Exception as e:
                logger.warning(f"Skipping {fpath}: {e}")

    return np.array(features), np.array(labels)


# ─── Video Preprocessing ─────────────────────────────────────────────────────

def extract_frames(video_path, num_frames=20):
    """
    Extract evenly-spaced frames from a video file.

    Args:
        video_path: path to the video file
        num_frames: number of frames to extract

    Returns:
        list of BGR numpy arrays
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise ValueError(f"Video has no frames: {video_path}")

    # Calculate frame indices to sample
    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()

    # Pad with last frame if needed
    while len(frames) < num_frames:
        if frames:
            frames.append(frames[-1].copy())
        else:
            frames.append(np.zeros((299, 299, 3), dtype=np.uint8))

    return frames[:num_frames]


def preprocess_video(video_input, num_frames=20, target_size=(299, 299), detect_face=True):
    """
    Preprocess a video for the InceptionResNetV2+LSTM detector.

    Args:
        video_input: file path (str) or file-like object
        num_frames: number of frames to extract
        target_size: per-frame size
        detect_face: whether to crop faces in each frame

    Returns:
        numpy array of shape (1, num_frames, H, W, 3) normalized to [0, 1]
    """
    if isinstance(video_input, str):
        video_path = video_input
    else:
        # Save uploaded file to temp location
        suffix = ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            video_input.seek(0)
            tmp.write(video_input.read())
            video_path = tmp.name

    try:
        raw_frames = extract_frames(video_path, num_frames)
    finally:
        if not isinstance(video_input, str) and os.path.exists(video_path):
            os.unlink(video_path)

    processed_frames = []
    for frame in raw_frames:
        if detect_face:
            face = _detect_and_crop_face(frame, target_size)
        else:
            face = cv2.resize(frame, target_size)
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype(np.float32) / 255.0
        processed_frames.append(face)

    sequence = np.array(processed_frames)
    return np.expand_dims(sequence, axis=0)


def load_video_dataset(dataset_dir, num_frames=20, target_size=(299, 299)):
    """
    Load videos from dataset_dir/real/ and dataset_dir/fake/ folders.

    Returns:
        X: numpy array of shape (N, num_frames, H, W, 3)
        y: numpy array of labels (0=real, 1=fake)
    """
    sequences = []
    labels = []

    for label_name, label_val in [("real", 0), ("fake", 1)]:
        folder = os.path.join(dataset_dir, label_name)
        if not os.path.isdir(folder):
            logger.warning(f"Directory not found: {folder}")
            continue

        files = [f for f in os.listdir(folder) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        for fname in tqdm(files, desc=f"Loading {label_name} videos"):
            fpath = os.path.join(folder, fname)
            try:
                seq = preprocess_video(fpath, num_frames, target_size, detect_face=True)
                sequences.append(seq[0])
                labels.append(label_val)
            except Exception as e:
                logger.warning(f"Skipping {fpath}: {e}")

    return np.array(sequences), np.array(labels)
