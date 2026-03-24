"""
Evaluation Script (Testing Phase)
===================================
Evaluate trained models on the held-out test set.
Generates detailed reports with metrics, ROC curves, and confusion matrices.

Usage:
    python evaluate.py --mode image
    python evaluate.py --mode audio
    python evaluate.py --mode video
    python evaluate.py --mode all
"""

import os
import json
import time
import argparse
import logging

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split

from config import (
    IMAGE_MODEL_PATH, AUDIO_MODEL_PATH, VIDEO_MODEL_PATH,
    IMAGE_DATASET_DIR, AUDIO_DATASET_DIR, VIDEO_DATASET_DIR,
    IMAGE_SIZE, AUDIO_SAMPLE_RATE, AUDIO_DURATION, N_MFCC,
    VIDEO_NUM_FRAMES, RESULTS_DIR, TEST_SPLIT, VALIDATION_SPLIT,
)

from data.preprocessing import load_image_dataset, load_audio_dataset, load_video_dataset
from utils.helpers import (
    compute_metrics, plot_roc_curve, plot_training_history,
    generate_classification_report, plot_metrics
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('evaluate')


# ═══════════════════════════════════════════════════════════════════════════════
# TASK BANNER UTILITY
# ═══════════════════════════════════════════════════════════════════════════════

def task_start(task_name):
    """Print a clear banner when a task starts."""
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    logger.info("")
    logger.info("╔" + "═" * 68 + "╗")
    logger.info(f"║  [TASK START] {task_name:<52} ║")
    logger.info(f"║  Started at: {timestamp:<53} ║")
    logger.info("╚" + "═" * 68 + "╝")
    return time.time()


def task_end(task_name, start_time):
    """Print a clear banner when a task ends."""
    elapsed = time.time() - start_time
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    logger.info("╔" + "═" * 68 + "╗")
    logger.info(f"║  [TASK END]   {task_name:<52} ║")
    logger.info(f"║  Finished at: {timestamp:<52} ║")
    logger.info(f"║  Duration: {elapsed:.1f}s{' ' * (56 - len(f'{elapsed:.1f}s'))} ║")
    logger.info("╚" + "═" * 68 + "╝")
    logger.info("")


def load_test_data(mode_name):
    """Load saved test data from training phase."""
    test_dir = os.path.join(RESULTS_DIR, "test_data")
    x_path = os.path.join(test_dir, f"{mode_name}_X_test.npy")
    y_path = os.path.join(test_dir, f"{mode_name}_y_test.npy")

    if os.path.exists(x_path) and os.path.exists(y_path):
        X_test = np.load(x_path)
        y_test = np.load(y_path)
        logger.info(f"Loaded saved test data: {len(X_test)} samples")
        return X_test, y_test

    logger.warning(f"Saved test data not found at {test_dir}. Will re-split from dataset.")
    return None, None


def load_fresh_test_data(mode_name):
    """Re-load dataset and extract test split (fallback if saved data missing)."""

    if mode_name == 'image':
        X, y = load_image_dataset(IMAGE_DATASET_DIR, target_size=IMAGE_SIZE)
    elif mode_name == 'audio':
        X, y = load_audio_dataset(AUDIO_DATASET_DIR, AUDIO_SAMPLE_RATE, AUDIO_DURATION, N_MFCC)
    elif mode_name == 'video':
        X, y = load_video_dataset(VIDEO_DATASET_DIR, VIDEO_NUM_FRAMES, IMAGE_SIZE)
    else:
        raise ValueError(f"Unknown mode: {mode_name}")

    if len(X) == 0:
        logger.error(f"No data found for mode '{mode_name}'")
        return None, None

    # Reproduce the same split as training (same random_state=42)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=42, stratify=y
    )
    logger.info(f"Re-split dataset: {len(X_test)} test samples from {len(X)} total")
    return X_test, y_test


def evaluate_model(mode_name, model_path):
    """Run full evaluation on a trained model."""
    t_total = task_start(f"Evaluating {mode_name.upper()} Detector")

    # Check model exists
    if not os.path.exists(model_path):
        logger.error(
            f"Model not found: {model_path}\n"
            f"Train first: python train.py --mode {mode_name}"
        )
        task_end(f"Evaluating {mode_name.upper()} Detector", t_total)
        return None

    # ── Load model ──
    t = task_start(f"Loading {mode_name.upper()} Model")
    logger.info(f"Loading model: {model_path}")
    model = load_model(model_path)
    logger.info(f"Model loaded — {model.count_params():,} parameters")
    task_end(f"Loading {mode_name.upper()} Model", t)

    # ── Load test data ──
    t = task_start(f"Loading {mode_name.upper()} Test Data")
    X_test, y_test = load_test_data(mode_name)
    if X_test is None:
        X_test, y_test = load_fresh_test_data(mode_name)
    if X_test is None:
        task_end(f"Loading {mode_name.upper()} Test Data", t)
        task_end(f"Evaluating {mode_name.upper()} Detector", t_total)
        return None
    logger.info(f"Test set: {len(X_test)} samples (Real: {np.sum(y_test == 0)}, Fake: {np.sum(y_test == 1)})")
    task_end(f"Loading {mode_name.upper()} Test Data", t)

    # ── Run inference ──
    t = task_start(f"Running Inference on {mode_name.upper()} Test Set")
    logger.info("Running inference on test set...")
    y_pred_probs = model.predict(X_test, verbose=1).flatten()
    task_end(f"Running Inference on {mode_name.upper()} Test Set", t)

    # ── Compute metrics ──
    t = task_start(f"Computing {mode_name.upper()} Metrics & Generating Reports")
    metrics = compute_metrics(y_test, y_pred_probs)

    # Print detailed report
    logger.info("\n" + "█" * 70)
    logger.info(f"  TEST RESULTS — {mode_name.upper()} DETECTOR")
    logger.info("█" * 70)

    report_text = generate_classification_report(y_test, y_pred_probs)
    for line in report_text.split('\n'):
        logger.info(line)

    # Save plots
    plots_dir = os.path.join(RESULTS_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # ROC Curve
    try:
        fig = plot_roc_curve(y_test, y_pred_probs)
        roc_path = os.path.join(plots_dir, f"roc_curve_{mode_name}.png")
        fig.savefig(roc_path, dpi=150, bbox_inches='tight')
        logger.info(f"📊 ROC curve saved: {roc_path}")
    except Exception as e:
        logger.warning(f"Could not save ROC curve: {e}")

    # Metrics bar chart + confusion matrix
    try:
        fig = plot_metrics(metrics)
        metrics_path = os.path.join(plots_dir, f"metrics_{mode_name}.png")
        fig.savefig(metrics_path, dpi=150, bbox_inches='tight')
        logger.info(f"📊 Metrics plot saved: {metrics_path}")
    except Exception as e:
        logger.warning(f"Could not save metrics plot: {e}")

    # Training history plots (if available)
    for phase in ['', '_phase1', '_phase2']:
        hist_path = os.path.join(RESULTS_DIR, f"training_history_{mode_name}{phase}.json")
        if os.path.exists(hist_path):
            try:
                with open(hist_path, 'r') as f:
                    hist_data = json.load(f)
                phase_label = phase.replace('_', ' ').strip() or 'training'
                fig = plot_training_history(hist_data)
                plot_path = os.path.join(plots_dir, f"training_curves_{mode_name}{phase}.png")
                fig.savefig(plot_path, dpi=150, bbox_inches='tight')
                logger.info(f"📊 Training curves ({phase_label}) saved: {plot_path}")
            except Exception as e:
                logger.warning(f"Could not plot training history: {e}")

    # Save JSON report
    report = {
        'mode': mode_name,
        'model_path': model_path,
        'test_samples': int(len(X_test)),
        'real_samples': int(np.sum(y_test == 0)),
        'fake_samples': int(np.sum(y_test == 1)),
        'metrics': {k: (v if k == 'confusion_matrix' else float(v)) for k, v in metrics.items()},
    }
    report_path = os.path.join(RESULTS_DIR, f"test_report_{mode_name}.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    logger.info(f"📁 Report saved: {report_path}")

    task_end(f"Computing {mode_name.upper()} Metrics & Generating Reports", t)
    logger.info("█" * 70)

    task_end(f"Evaluating {mode_name.upper()} Detector", t_total)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Trained Deepfake Detection Models on Test Set',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script evaluates trained models on the held-out test set
(data the model never saw during training or validation).

Examples:
  python evaluate.py --mode image
  python evaluate.py --mode audio
  python evaluate.py --mode video
  python evaluate.py --mode all

Output:
  - Console: full classification report with all metrics
  - results/test_report_{mode}.json: machine-readable report
  - results/plots/roc_curve_{mode}.png: ROC curve
  - results/plots/metrics_{mode}.png: performance bar chart + confusion matrix
  - results/plots/training_curves_{mode}.png: loss/accuracy over epochs
        """
    )
    parser.add_argument(
        '--mode', type=str, required=True,
        choices=['image', 'audio', 'video', 'all'],
        help='Which model to evaluate'
    )

    args = parser.parse_args()

    model_map = {
        'image': IMAGE_MODEL_PATH,
        'audio': AUDIO_MODEL_PATH,
        'video': VIDEO_MODEL_PATH,
    }

    modes = ['image', 'audio', 'video'] if args.mode == 'all' else [args.mode]

    t_total = task_start("Evaluation Pipeline")

    all_results = {}
    for mode in modes:
        metrics = evaluate_model(mode, model_map[mode])
        if metrics:
            all_results[mode] = metrics

    # Print summary if evaluating multiple models
    if len(all_results) > 1:
        logger.info("\n" + "=" * 70)
        logger.info("  SUMMARY — ALL MODELS")
        logger.info("=" * 70)
        logger.info(f"{'Model':<10} │ {'Accuracy':>10} │ {'Precision':>10} │ {'Recall':>10} │ {'F1':>10} │ {'AUC':>10}")
        logger.info("─" * 70)
        for mode, m in all_results.items():
            logger.info(
                f"{mode:<10} │ {m['accuracy']:10.4f} │ {m['precision']:10.4f} │ "
                f"{m['recall']:10.4f} │ {m['f1_score']:10.4f} │ {m['auc']:10.4f}"
            )

    logger.info(f"\n📁 All results saved to: {RESULTS_DIR}")
    task_end("Evaluation Pipeline", t_total)


if __name__ == '__main__':
    main()
