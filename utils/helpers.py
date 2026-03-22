"""
Utility Helper Functions
=========================
Grad-CAM visualization, confidence gauges, metrics, and result formatting.
"""

import io
import logging

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import librosa
import librosa.display
import soundfile as sf
from PIL import Image

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve as sk_roc_curve
)

logger = logging.getLogger(__name__)


# ─── Grad-CAM Visualization ──────────────────────────────────────────────────

def generate_gradcam(model, image_array, layer_name=None):
    """
    Generate Grad-CAM heatmap for an image prediction.

    Args:
        model: Keras model
        image_array: preprocessed image array of shape (1, H, W, 3)
        layer_name: name of the convolutional layer to visualize
                    (auto-detected if None)

    Returns:
        heatmap: numpy array of shape (H, W) with values in [0, 1]
    """
    if layer_name is None:
        # Find the last conv layer automatically
        for layer in reversed(model.layers):
            if hasattr(layer, 'output') and len(layer.output.shape) == 4:
                layer_name = layer.name
                break
            # Check inside nested models
            if hasattr(layer, 'layers'):
                for sub_layer in reversed(layer.layers):
                    if hasattr(sub_layer, 'output') and len(sub_layer.output.shape) == 4:
                        layer_name = sub_layer.name
                        break
                if layer_name:
                    break

    if layer_name is None:
        logger.warning("No conv layer found for Grad-CAM")
        return np.zeros(image_array.shape[1:3])

    try:
        # Build gradient model
        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[model.get_layer(layer_name).output, model.output]
        )
    except ValueError:
        # Try to find in nested models
        for layer in model.layers:
            if hasattr(layer, 'get_layer'):
                try:
                    target_layer = layer.get_layer(layer_name)
                    grad_model = tf.keras.models.Model(
                        inputs=model.input,
                        outputs=[target_layer.output, model.output]
                    )
                    break
                except ValueError:
                    continue
        else:
            logger.warning(f"Layer '{layer_name}' not accessible for Grad-CAM")
            return np.zeros(image_array.shape[1:3])

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(image_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_output)
    if grads is None:
        return np.zeros(image_array.shape[1:3])

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    # Resize to image size
    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (image_array.shape[2], image_array.shape[1]))

    return heatmap


def overlay_gradcam(image_array, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        image_array: image of shape (H, W, 3) with values in [0, 1]
        heatmap: heatmap of shape (H, W) with values in [0, 1]
        alpha: overlay transparency

    Returns:
        PIL Image with heatmap overlay
    """
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    heatmap_colored = heatmap_colored.astype(np.float32) / 255.0

    img = image_array.copy()
    if img.max() <= 1.0:
        img = img.astype(np.float32)
    else:
        img = img.astype(np.float32) / 255.0

    overlay = (1 - alpha) * img + alpha * heatmap_colored
    overlay = np.clip(overlay, 0, 1)
    overlay = np.uint8(255 * overlay)

    return Image.fromarray(overlay)


# ─── Visualization Functions ─────────────────────────────────────────────────

def plot_confidence_gauge(fake_probability, figsize=(8, 2)):
    """
    Create a horizontal confidence bar showing real vs fake probability.

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    real_prob = 1 - fake_probability
    colors = ['#2ecc71', '#e74c3c']  # Green for real, Red for fake

    ax.barh([''], [real_prob], color=colors[0], label=f'REAL ({real_prob:.1%})')
    ax.barh([''], [fake_probability], left=[real_prob], color=colors[1],
            label=f'FAKE ({fake_probability:.1%})')

    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability', fontsize=12)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.35),
              ncol=2, fontsize=11, frameon=False)
    ax.axvline(x=0.5, color='#333333', linestyle='--', linewidth=1, alpha=0.7)

    plt.tight_layout()
    return fig


def plot_mfcc_spectrogram(audio_input, sr=22050, duration=5, n_mfcc=40, figsize=(10, 4)):
    """
    Plot the MFCC spectrogram of an audio file.

    Returns:
        matplotlib Figure
    """
    if isinstance(audio_input, str):
        y, _ = librosa.load(audio_input, sr=sr, duration=duration)
    else:
        audio_input.seek(0)
        y, orig_sr = sf.read(io.BytesIO(audio_input.read()))
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)
        if orig_sr != sr:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
        target_length = sr * duration
        if len(y) > target_length:
            y = y[:target_length]
        else:
            y = np.pad(y, (0, max(0, target_length - len(y))))

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    fig, ax = plt.subplots(figsize=figsize)
    img = librosa.display.specshow(mfccs, x_axis='time', sr=sr, ax=ax, cmap='coolwarm')
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    ax.set_title('MFCC Features', fontsize=14, fontweight='bold')
    ax.set_ylabel('MFCC Coefficient')
    ax.set_xlabel('Time (s)')

    plt.tight_layout()
    return fig


def plot_frame_timeline(per_frame_scores, figsize=(10, 3)):
    """
    Plot per-frame deepfake probability timeline for video analysis.

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    frames = range(1, len(per_frame_scores) + 1)
    colors = ['#e74c3c' if s >= 0.5 else '#2ecc71' for s in per_frame_scores]

    ax.bar(frames, per_frame_scores, color=colors, alpha=0.8, edgecolor='white')
    ax.axhline(y=0.5, color='#333333', linestyle='--', linewidth=1, alpha=0.7,
               label='Decision threshold')
    ax.set_xlabel('Frame', fontsize=12)
    ax.set_ylabel('Fake Probability', fontsize=12)
    ax.set_title('Per-Frame Deepfake Analysis', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.legend()

    plt.tight_layout()
    return fig


# ─── Result Formatting ───────────────────────────────────────────────────────

def format_result(prediction_dict):
    """Format prediction result for display."""
    label = prediction_dict['label']
    confidence = prediction_dict['confidence']

    if label == "FAKE":
        emoji = "🚨"
        color = "red"
    else:
        emoji = "✅"
        color = "green"

    return {
        'emoji': emoji,
        'color': color,
        'label': label,
        'confidence': confidence,
        'display_text': f"{emoji} **{label}** (Confidence: {confidence:.1%})",
    }


# ─── Metrics ─────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred_probs, threshold=0.5):
    """
    Compute classification metrics.

    Returns:
        dict with accuracy, precision, recall, f1, auc
    """
    y_pred = (np.array(y_pred_probs) >= threshold).astype(int)

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }

    try:
        metrics['auc'] = roc_auc_score(y_true, y_pred_probs)
    except ValueError:
        metrics['auc'] = 0.0

    return metrics


def plot_metrics(metrics_dict, figsize=(10, 4)):
    """
    Create a visual summary of model performance metrics.

    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Bar chart of metrics
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    metric_values = [
        metrics_dict.get('accuracy', 0),
        metrics_dict.get('precision', 0),
        metrics_dict.get('recall', 0),
        metrics_dict.get('f1_score', 0),
        metrics_dict.get('auc', 0),
    ]

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
    axes[0].barh(metric_names, metric_values, color=colors)
    axes[0].set_xlim(0, 1)
    axes[0].set_title('Performance Metrics', fontsize=13, fontweight='bold')
    for i, v in enumerate(metric_values):
        axes[0].text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=10)

    # Confusion matrix
    cm = np.array(metrics_dict.get('confusion_matrix', [[0, 0], [0, 0]]))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'])
    axes[1].set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.tight_layout()
    return fig


# ─── Evaluation Visualizations ───────────────────────────────────────────────

def plot_roc_curve(y_true, y_pred_probs, figsize=(7, 6)):
    """
    Plot ROC curve with AUC score.

    Args:
        y_true: true labels (0/1)
        y_pred_probs: predicted probabilities for class 1 (fake)

    Returns:
        matplotlib Figure
    """

    fpr, tpr, thresholds = sk_roc_curve(y_true, y_pred_probs)
    auc_val = roc_auc_score(y_true, y_pred_probs)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color='#3498db', linewidth=2.5,
            label=f'ROC Curve (AUC = {auc_val:.4f})')
    ax.plot([0, 1], [0, 1], color='#bdc3c7', linestyle='--', linewidth=1,
            label='Random Baseline')

    ax.fill_between(fpr, tpr, alpha=0.15, color='#3498db')

    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_training_history(history_dict, figsize=(14, 4)):
    """
    Plot training curves from a history dictionary (or history.history).

    Plots: loss, accuracy, and AUC (if available) across epochs.

    Args:
        history_dict: dict with keys like 'loss', 'val_loss', 'accuracy', etc.

    Returns:
        matplotlib Figure
    """
    n_plots = 2
    if 'auc' in history_dict:
        n_plots = 3

    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    epochs = range(1, len(history_dict.get('loss', [])) + 1)

    # Loss
    axes[0].plot(epochs, history_dict.get('loss', []), 'b-', label='Train Loss', linewidth=1.5)
    axes[0].plot(epochs, history_dict.get('val_loss', []), 'r-', label='Val Loss', linewidth=1.5)
    axes[0].set_title('Loss', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history_dict.get('accuracy', []), 'b-', label='Train Acc', linewidth=1.5)
    axes[1].plot(epochs, history_dict.get('val_accuracy', []), 'r-', label='Val Acc', linewidth=1.5)
    axes[1].set_title('Accuracy', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # AUC (if available)
    if n_plots == 3:
        axes[2].plot(epochs, history_dict.get('auc', []), 'b-', label='Train AUC', linewidth=1.5)
        axes[2].plot(epochs, history_dict.get('val_auc', []), 'r-', label='Val AUC', linewidth=1.5)
        axes[2].set_title('AUC', fontsize=13, fontweight='bold')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('AUC')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def generate_classification_report(y_true, y_pred_probs, threshold=0.5):
    """
    Generate a formatted classification report as text.

    Args:
        y_true: true labels (0/1)
        y_pred_probs: predicted probabilities for class 1 (fake)
        threshold: decision threshold

    Returns:
        str: formatted multi-line report
    """
    y_pred = (np.array(y_pred_probs) >= threshold).astype(int)
    metrics = compute_metrics(y_true, y_pred_probs, threshold)
    cm = metrics['confusion_matrix']

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════╗",
        "║              CLASSIFICATION REPORT                      ║",
        "╠══════════════════════════════════════════════════════════╣",
        f"║  Accuracy:   {metrics['accuracy']:.4f}                                ║",
        f"║  Precision:  {metrics['precision']:.4f}                                ║",
        f"║  Recall:     {metrics['recall']:.4f}                                ║",
        f"║  F1-Score:   {metrics['f1_score']:.4f}                                ║",
        f"║  AUC-ROC:    {metrics['auc']:.4f}                                ║",
        "╠══════════════════════════════════════════════════════════╣",
        "║  Confusion Matrix:                                      ║",
        "║                    Predicted REAL  Predicted FAKE        ║",
        f"║  Actual REAL          {cm[0][0]:5d}          {cm[0][1]:5d}             ║",
        f"║  Actual FAKE          {cm[1][0]:5d}          {cm[1][1]:5d}             ║",
        "╠══════════════════════════════════════════════════════════╣",
        f"║  Total Samples: {len(y_true):5d}                                 ║",
        f"║  Real: {int(np.sum(np.array(y_true) == 0)):5d}  |  Fake: {int(np.sum(np.array(y_true) == 1)):5d}                       ║",
        f"║  Threshold: {threshold:.2f}                                    ║",
        "╚══════════════════════════════════════════════════════════╝",
        "",
    ]

    return "\n".join(lines)
