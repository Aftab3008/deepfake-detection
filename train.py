"""
Training Script
================
GPU-optimized, 2-phase training for image, audio, and video deepfake detection.

3-Phase Pipeline:
  Phase 1: Train classification head with frozen base (fast convergence)
  Phase 2: Fine-tune unfrozen base layers with lower LR (high accuracy)
  → Save trained model + training history
  → Hold out a separate TEST set (never seen during training)

Usage:
    python train.py --mode image
    python train.py --mode audio
    python train.py --mode video
    python train.py --mode all
"""

import os
import sys
import json
import time
import argparse
import logging
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard, Callback
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    IMAGE_DATASET_DIR, IMAGE_MODEL_PATH, IMAGE_SIZE,
    AUDIO_DATASET_DIR, AUDIO_MODEL_PATH,
    AUDIO_SAMPLE_RATE, AUDIO_DURATION, N_MFCC,
    VIDEO_DATASET_DIR, VIDEO_MODEL_PATH,
    VIDEO_NUM_FRAMES, LOG_DIR, RESULTS_DIR,
    BATCH_SIZE, EPOCHS, VALIDATION_SPLIT, TEST_SPLIT,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR,
    FINE_TUNE_EPOCHS, FINE_TUNE_LR, FINE_TUNE_LAYERS,
    LEARNING_RATE, COSINE_DECAY_ALPHA, SWA_START_FRACTION,
)
from data.preprocessing import load_image_dataset, load_audio_dataset, load_video_dataset
from models.image_detector import build_image_model
from models.image_detector import unfreeze_for_fine_tuning as unfreeze_image
from models.audio_detector import build_audio_model
from models.video_detector import build_video_model
from models.video_detector import unfreeze_for_fine_tuning as unfreeze_video
from utils.helpers import compute_metrics

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('train')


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


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

class EpochMetricsLogger(Callback):
    """
    Logs detailed metrics after EVERY epoch so you can monitor training.
    Prints: epoch, loss, accuracy, val_loss, val_accuracy, val_auc, LR.
    """

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = float(self.model.optimizer.learning_rate)

        # Build the per-epoch metrics line
        parts = [f"Epoch {epoch + 1:3d}"]
        parts.append(f"loss={logs.get('loss', 0):.4f}")
        parts.append(f"acc={logs.get('accuracy', 0):.4f}")
        parts.append(f"auc={logs.get('auc', 0):.4f}")
        parts.append(f"prec={logs.get('precision', 0):.4f}")
        parts.append(f"rec={logs.get('recall', 0):.4f}")
        parts.append(f"│ val_loss={logs.get('val_loss', 0):.4f}")
        parts.append(f"val_acc={logs.get('val_accuracy', 0):.4f}")
        parts.append(f"val_auc={logs.get('val_auc', 0):.4f}")
        parts.append(f"val_prec={logs.get('val_precision', 0):.4f}")
        parts.append(f"val_rec={logs.get('val_recall', 0):.4f}")
        parts.append(f"│ lr={lr:.2e}")

        logger.info(" | ".join(parts))


class ConvergenceDetector(Callback):
    """
    Detects convergence and overfitting, logs clear messages.
    - Convergence: val_loss stops improving for `patience` epochs
    - Overfitting: train_loss keeps decreasing but val_loss increases
    - Tracks generalization gap (train_loss vs val_loss)
    """

    def __init__(self, patience=5):
        super().__init__()
        self.patience = patience
        self.best_val_loss = float('inf')
        self.wait = 0
        self.overfit_count = 0
        self.prev_train_loss = float('inf')

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get('val_loss', float('inf'))
        train_loss = logs.get('loss', float('inf'))

        # Track generalization gap
        gap = abs(train_loss - val_loss)
        gap_ratio = gap / (train_loss + 1e-8)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.wait = 0
            self.overfit_count = 0
        else:
            self.wait += 1
            # Overfitting: training loss decreasing but val loss not
            if train_loss < self.prev_train_loss and val_loss > self.best_val_loss:
                self.overfit_count += 1
                if self.overfit_count >= 3:
                    logger.warning(
                        f"⚠️ OVERFITTING DETECTED at epoch {epoch + 1}: "
                        f"train_loss={train_loss:.4f} << val_loss={val_loss:.4f} "
                        f"(gap={gap:.4f}, ratio={gap_ratio:.2%}, "
                        f"consecutive={self.overfit_count} epochs)"
                    )
            else:
                self.overfit_count = 0

            if self.wait >= self.patience:
                logger.info(
                    f"✅ CONVERGENCE REACHED at epoch {epoch + 1}: "
                    f"val_loss hasn't improved for {self.patience} epochs "
                    f"(best={self.best_val_loss:.4f}). Stopping early."
                )

        self.prev_train_loss = train_loss


class StochasticWeightAveraging(Callback):
    """
    Stochastic Weight Averaging (SWA) — averages model weights from the last
    portion of training for better generalization and flatter loss minima.

    This is a robust overfitting prevention technique that produces models
    that generalize better by finding wider optima in the loss landscape.
    """

    def __init__(self, start_fraction=0.75):
        super().__init__()
        self.start_fraction = start_fraction
        self.swa_weights = None
        self.swa_count = 0
        self.total_epochs = None

    def on_train_begin(self, logs=None):
        self.total_epochs = self.params.get('epochs', 100)
        self.swa_start_epoch = int(self.total_epochs * self.start_fraction)
        logger.info(
            f"📊 SWA will begin averaging weights from epoch {self.swa_start_epoch + 1}"
        )

    def on_epoch_end(self, epoch, logs=None):
        if epoch >= self.swa_start_epoch:
            current_weights = self.model.get_weights()
            if self.swa_weights is None:
                self.swa_weights = [w.copy() for w in current_weights]
                self.swa_count = 1
            else:
                self.swa_count += 1
                for i in range(len(self.swa_weights)):
                    self.swa_weights[i] = (
                        self.swa_weights[i] * (self.swa_count - 1) + current_weights[i]
                    ) / self.swa_count

    def on_train_end(self, logs=None):
        if self.swa_weights is not None and self.swa_count > 1:
            logger.info(
                f"📊 SWA: Applying averaged weights from {self.swa_count} checkpoints"
            )
            self.model.set_weights(self.swa_weights)
        else:
            logger.info("📊 SWA: Training ended before SWA start — no averaging applied")


class CosineAnnealingScheduler(Callback):
    """
    Cosine Annealing LR Schedule — smoothly decays the learning rate
    following a cosine curve. This helps the model converge to better
    optima compared to step-based LR reduction.
    """

    def __init__(self, initial_lr, total_epochs, alpha=0.01):
        super().__init__()
        self.initial_lr = initial_lr
        self.total_epochs = total_epochs
        self.alpha = alpha  # Minimum LR ratio

    def on_epoch_begin(self, epoch, logs=None):
        # Cosine annealing: lr = alpha + (1 - alpha) * 0.5 * (1 + cos(pi * epoch / T))
        cosine_decay = 0.5 * (1 + np.cos(np.pi * epoch / self.total_epochs))
        new_lr = self.alpha * self.initial_lr + (1 - self.alpha) * self.initial_lr * cosine_decay
        tf.keras.backend.set_value(self.model.optimizer.learning_rate, new_lr)


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def log_gpu_info():
    """Print GPU information at startup."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', 'Unknown')
            logger.info(f"GPU: {name} ({gpu.name})")
    else:
        logger.warning("No GPU detected — training will be slow on CPU")


def get_class_weights(y):
    """Compute balanced class weights to handle imbalanced datasets."""
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    class_weight = dict(zip(classes.astype(int), weights))
    logger.info(f"Class weights: {class_weight}")
    return class_weight


def three_way_split(X, y, val_split=0.15, test_split=0.15, random_state=42):
    """
    Split data into train / validation / test sets.

    Args:
        X, y: features and labels
        val_split: fraction for validation
        test_split: fraction for test
        random_state: seed for reproducibility

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_split, random_state=random_state, stratify=y
    )

    # Second split: separate validation from remaining
    val_fraction = val_split / (1 - test_split)  # Adjust fraction relative to remaining
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction, random_state=random_state, stratify=y_temp
    )

    logger.info(
        f"Data split — Train: {len(X_train)} ({len(X_train)/len(X):.0%}) | "
        f"Val: {len(X_val)} ({len(X_val)/len(X):.0%}) | "
        f"Test: {len(X_test)} ({len(X_test)/len(X):.0%})"
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def get_callbacks(model_save_path, mode_name, patience_es=10, patience_lr=5,
                  total_epochs=100, initial_lr=None):
    """Create training callbacks with per-epoch logging, convergence detection,
    cosine annealing, and stochastic weight averaging."""
    log_subdir = os.path.join(LOG_DIR, f"{mode_name}_{int(time.time())}")
    lr = initial_lr or LEARNING_RATE

    callbacks = [
        EpochMetricsLogger(),
        ConvergenceDetector(patience=patience_es),
        CosineAnnealingScheduler(
            initial_lr=lr,
            total_epochs=total_epochs,
            alpha=COSINE_DECAY_ALPHA
        ),
        StochasticWeightAveraging(start_fraction=SWA_START_FRACTION),
        EarlyStopping(
            monitor='val_auc',
            patience=patience_es,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=log_subdir,
            histogram_freq=1,
            update_freq='epoch',
            profile_batch=0,
        ),
    ]

    logger.info(f"TensorBoard logs: {log_subdir}")
    logger.info(f"   Run: tensorboard --logdir {LOG_DIR}")
    return callbacks


def save_training_history(history, mode_name, phase_name=""):
    """Save training history to JSON for later review."""
    hist_dict = {}
    for key, values in history.history.items():
        hist_dict[key] = [float(v) for v in values]

    suffix = f"_{phase_name}" if phase_name else ""
    filename = f"training_history_{mode_name}{suffix}.json"
    filepath = os.path.join(RESULTS_DIR, filename)

    with open(filepath, 'w') as f:
        json.dump(hist_dict, f, indent=2)

    logger.info(f"📁 Training history saved: {filepath}")
    return filepath


def save_test_data(X_test, y_test, mode_name):
    """Save test split to disk so evaluate.py can use it."""
    test_dir = os.path.join(RESULTS_DIR, "test_data")
    os.makedirs(test_dir, exist_ok=True)

    np.save(os.path.join(test_dir, f"{mode_name}_X_test.npy"), X_test)
    np.save(os.path.join(test_dir, f"{mode_name}_y_test.npy"), y_test)

    logger.info(f"Test data saved: {test_dir}/{mode_name}_*.npy ({len(X_test)} samples)")


def log_epoch_summary(history):
    """Print a summary table of all epochs after training completes."""
    logger.info("\n" + "═" * 80)
    logger.info("  EPOCH SUMMARY")
    logger.info("═" * 80)
    logger.info(f"{'Epoch':>5} │ {'Loss':>8} │ {'Acc':>8} │ {'AUC':>8} │ {'Val Loss':>8} │ {'Val Acc':>8} │ {'Val AUC':>8}")
    logger.info("─" * 80)

    n_epochs = len(history.history.get('loss', []))
    for i in range(n_epochs):
        logger.info(
            f"{i+1:5d} │ "
            f"{history.history.get('loss', [0])[i]:8.4f} │ "
            f"{history.history.get('accuracy', [0])[i]:8.4f} │ "
            f"{history.history.get('auc', [0])[i]:8.4f} │ "
            f"{history.history.get('val_loss', [0])[i]:8.4f} │ "
            f"{history.history.get('val_accuracy', [0])[i]:8.4f} │ "
            f"{history.history.get('val_auc', [0])[i]:8.4f}"
        )

    logger.info("═" * 80)


def run_test_evaluation(model, X_test, y_test, mode_name):
    """
    Run final evaluation on the held-out TEST set (never seen during training).
    This is the true performance measure.
    """
    t = task_start(f"Test Evaluation — {mode_name.upper()}")

    logger.info(f"Test samples: {len(X_test)} (Real: {np.sum(y_test == 0)}, Fake: {np.sum(y_test == 1)})")

    # Evaluate
    results = model.evaluate(X_test, y_test, verbose=0)
    metric_names = model.metrics_names
    for name, val in zip(metric_names, results):
        logger.info(f"  TEST {name}: {val:.4f}")

    # Detailed metrics
    y_pred_probs = model.predict(X_test, verbose=0).flatten()
    metrics = compute_metrics(y_test, y_pred_probs)

    logger.info("\n— Detailed Test Metrics —")
    for k, v in metrics.items():
        if k != 'confusion_matrix':
            logger.info(f"  {k}: {v:.4f}")
    logger.info(f"  Confusion Matrix:")
    cm = metrics['confusion_matrix']
    logger.info(f"              Predicted REAL  Predicted FAKE")
    logger.info(f"  Actual REAL     {cm[0][0]:5d}          {cm[0][1]:5d}")
    logger.info(f"  Actual FAKE     {cm[1][0]:5d}          {cm[1][1]:5d}")

    # Save test report
    report = {
        'mode': mode_name,
        'test_samples': int(len(X_test)),
        'metrics': {k: (v if k == 'confusion_matrix' else float(v)) for k, v in metrics.items()},
    }
    report_path = os.path.join(RESULTS_DIR, f"test_report_{mode_name}.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    logger.info(f"\n📁 Test report saved: {report_path}")

    task_end(f"Test Evaluation — {mode_name.upper()}", t)
    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE TRAINING (2-Phase + Test)
# ═══════════════════════════════════════════════════════════════════════════════

def train_image_model():
    """Train the image deepfake detection model with 2-phase + test evaluation."""
    t_total = task_start("IMAGE MODEL TRAINING (Full Pipeline)")

    # ── Load dataset ──
    t = task_start("Loading Image Dataset")
    logger.info(f"Loading images from: {IMAGE_DATASET_DIR}")
    X, y = load_image_dataset(IMAGE_DATASET_DIR, target_size=IMAGE_SIZE)

    if len(X) == 0:
        logger.error(
            f"No images found in {IMAGE_DATASET_DIR}.\n"
            f"Expected structure:\n"
            f"  {IMAGE_DATASET_DIR}/real/  (real images)\n"
            f"  {IMAGE_DATASET_DIR}/fake/  (fake images)\n"
            f"Run setup_dataset.py first or place your images manually."
        )
        task_end("Loading Image Dataset", t)
        return
    logger.info(f"Loaded {len(X)} images — Real: {np.sum(y == 0)}, Fake: {np.sum(y == 1)}")
    task_end("Loading Image Dataset", t)

    # ── Data splitting ──
    t = task_start("Splitting Image Data (Train/Val/Test)")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
        X, y, val_split=VALIDATION_SPLIT, test_split=TEST_SPLIT
    )
    save_test_data(X_test, y_test, 'image')
    task_end("Splitting Image Data (Train/Val/Test)", t)

    # ── Class weights ──
    class_weight = get_class_weights(y_train)

    # ── Build model ──
    t = task_start("Building Image Model")
    model = build_image_model()
    model.summary(print_fn=logger.info)
    task_end("Building Image Model", t)

    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.7, 1.3],
        shear_range=0.1,
        channel_shift_range=30,
        fill_mode='reflect',
    )

    # ── Phase 1: Train head (frozen base) ──
    t = task_start("Phase 1 — Training Classification Head (Base Frozen)")

    callbacks = get_callbacks(
        IMAGE_MODEL_PATH, 'image_phase1',
        patience_es=EARLY_STOPPING_PATIENCE,
        patience_lr=REDUCE_LR_PATIENCE,
        total_epochs=EPOCHS,
        initial_lr=LEARNING_RATE
    )

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=0  # Suppress default logs; our callback handles logging
    )

    log_epoch_summary(history)
    save_training_history(history, 'image', 'phase1')

    logger.info("\n— Phase 1 Evaluation —")
    results = model.evaluate(X_val, y_val, verbose=0)
    logger.info(f"Val Loss: {results[0]:.4f} | Accuracy: {results[1]:.4f} | AUC: {results[2]:.4f}")
    task_end("Phase 1 — Training Classification Head (Base Frozen)", t)

    # ── Phase 2: Fine-tune base layers ──
    t = task_start(f"Phase 2 — Fine-Tuning (Unfreezing Last {FINE_TUNE_LAYERS} Layers)")

    model = unfreeze_image(model, num_layers_to_unfreeze=FINE_TUNE_LAYERS,
                           fine_tune_lr=FINE_TUNE_LR)

    callbacks_ft = get_callbacks(
        IMAGE_MODEL_PATH, 'image_phase2',
        patience_es=EARLY_STOPPING_PATIENCE,
        patience_lr=REDUCE_LR_PATIENCE,
        total_epochs=FINE_TUNE_EPOCHS,
        initial_lr=FINE_TUNE_LR
    )

    history_ft = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks_ft,
        class_weight=class_weight,
        verbose=0
    )

    log_epoch_summary(history_ft)
    save_training_history(history_ft, 'image', 'phase2')
    task_end(f"Phase 2 — Fine-Tuning (Unfreezing Last {FINE_TUNE_LAYERS} Layers)", t)

    # ── Test evaluation (held-out test set) ──
    run_test_evaluation(model, X_test, y_test, 'image')

    logger.info(f"\nImage model saved to: {IMAGE_MODEL_PATH}")
    task_end("IMAGE MODEL TRAINING (Full Pipeline)", t_total)
    return history_ft


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIO TRAINING + Test
# ═══════════════════════════════════════════════════════════════════════════════

def train_audio_model():
    """Train the audio deepfake detection model with test evaluation."""
    t_total = task_start("AUDIO MODEL TRAINING (Full Pipeline)")

    # ── Load dataset ──
    t = task_start("Loading Audio Dataset")
    logger.info(f"Loading audio from: {AUDIO_DATASET_DIR}")
    X, y = load_audio_dataset(AUDIO_DATASET_DIR, AUDIO_SAMPLE_RATE, AUDIO_DURATION, N_MFCC)

    if len(X) == 0:
        logger.error(
            f"No audio files found in {AUDIO_DATASET_DIR}.\n"
            f"Expected structure:\n"
            f"  {AUDIO_DATASET_DIR}/real/  (real audio files)\n"
            f"  {AUDIO_DATASET_DIR}/fake/  (fake audio files)\n"
            f"Run setup_dataset.py first or place your audio files manually."
        )
        task_end("Loading Audio Dataset", t)
        return
    logger.info(f"Loaded {len(X)} audio clips — Real: {np.sum(y == 0)}, Fake: {np.sum(y == 1)}")
    task_end("Loading Audio Dataset", t)

    # ── Data splitting ──
    t = task_start("Splitting Audio Data (Train/Val/Test)")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
        X, y, val_split=VALIDATION_SPLIT, test_split=TEST_SPLIT
    )
    save_test_data(X_test, y_test, 'audio')
    task_end("Splitting Audio Data (Train/Val/Test)", t)

    # Class weights
    class_weight = get_class_weights(y_train)

    # ── Build model ──
    t = task_start("Building Audio Model")
    input_shape = X_train.shape[1:]
    model = build_audio_model(input_shape=input_shape)
    model.summary(print_fn=logger.info)
    task_end("Building Audio Model", t)

    # GPU-optimized data pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(len(X_train)).batch(BATCH_SIZE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    # ── Train ──
    t = task_start("Training Audio Model (Single Phase)")

    callbacks = get_callbacks(
        AUDIO_MODEL_PATH, 'audio',
        patience_es=EARLY_STOPPING_PATIENCE,
        patience_lr=REDUCE_LR_PATIENCE,
        total_epochs=EPOCHS,
        initial_lr=LEARNING_RATE
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=0
    )

    log_epoch_summary(history)
    save_training_history(history, 'audio')
    task_end("Training Audio Model (Single Phase)", t)

    # ── Test evaluation ──
    run_test_evaluation(model, X_test, y_test, 'audio')

    logger.info(f"\nAudio model saved to: {AUDIO_MODEL_PATH}")
    task_end("AUDIO MODEL TRAINING (Full Pipeline)", t_total)
    return history


# ═══════════════════════════════════════════════════════════════════════════════
# VIDEO TRAINING (2-Phase + Test)
# ═══════════════════════════════════════════════════════════════════════════════

def train_video_model():
    """Train the video deepfake detection model with 2-phase + test evaluation."""
    t_total = task_start("VIDEO MODEL TRAINING (Full Pipeline)")

    # ── Load dataset ──
    t = task_start("Loading Video Dataset")
    logger.info(f"Loading videos from: {VIDEO_DATASET_DIR}")
    X, y = load_video_dataset(VIDEO_DATASET_DIR, VIDEO_NUM_FRAMES, IMAGE_SIZE)

    if len(X) == 0:
        logger.error(
            f"No videos found in {VIDEO_DATASET_DIR}.\n"
            f"Expected structure:\n"
            f"  {VIDEO_DATASET_DIR}/real/  (real videos)\n"
            f"  {VIDEO_DATASET_DIR}/fake/  (fake videos)\n"
            f"Run setup_dataset.py first or place your videos manually."
        )
        task_end("Loading Video Dataset", t)
        return
    logger.info(f"Loaded {len(X)} videos — Real: {np.sum(y == 0)}, Fake: {np.sum(y == 1)}")
    task_end("Loading Video Dataset", t)

    # ── Data splitting ──
    t = task_start("Splitting Video Data (Train/Val/Test)")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = three_way_split(
        X, y, val_split=VALIDATION_SPLIT, test_split=TEST_SPLIT
    )
    save_test_data(X_test, y_test, 'video')
    task_end("Splitting Video Data (Train/Val/Test)", t)

    class_weight = get_class_weights(y_train)

    # ── Build model ──
    t = task_start("Building Video Model")
    model = build_video_model(
        num_frames=VIDEO_NUM_FRAMES,
        frame_shape=(*IMAGE_SIZE, 3)
    )
    model.summary(print_fn=logger.info)
    task_end("Building Video Model", t)

    # Smaller batch for video (memory-heavy)
    video_batch_size = max(2, BATCH_SIZE // 4)

    # GPU-optimized data pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(len(X_train)).batch(video_batch_size)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_ds = val_ds.batch(video_batch_size).prefetch(tf.data.AUTOTUNE)

    # ── Phase 1: Train LSTM head (frozen base) ──
    t = task_start("Phase 1 — Training LSTM Head (Base Frozen)")

    callbacks = get_callbacks(
        VIDEO_MODEL_PATH, 'video_phase1',
        patience_es=EARLY_STOPPING_PATIENCE,
        patience_lr=REDUCE_LR_PATIENCE,
        total_epochs=EPOCHS,
        initial_lr=LEARNING_RATE
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=0
    )

    log_epoch_summary(history)
    save_training_history(history, 'video', 'phase1')

    logger.info("\n— Phase 1 Evaluation —")
    results = model.evaluate(val_ds, verbose=0)
    logger.info(f"Val Loss: {results[0]:.4f} | Accuracy: {results[1]:.4f} | AUC: {results[2]:.4f}")
    task_end("Phase 1 — Training LSTM Head (Base Frozen)", t)

    # ── Phase 2: Fine-tune base ──
    t = task_start(f"Phase 2 — Fine-Tuning (Unfreezing Last {FINE_TUNE_LAYERS} Layers)")

    model = unfreeze_video(model, num_layers_to_unfreeze=FINE_TUNE_LAYERS,
                           fine_tune_lr=FINE_TUNE_LR)

    callbacks_ft = get_callbacks(
        VIDEO_MODEL_PATH, 'video_phase2',
        patience_es=EARLY_STOPPING_PATIENCE,
        patience_lr=REDUCE_LR_PATIENCE,
        total_epochs=FINE_TUNE_EPOCHS,
        initial_lr=FINE_TUNE_LR
    )

    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks_ft,
        class_weight=class_weight,
        verbose=0
    )

    log_epoch_summary(history_ft)
    save_training_history(history_ft, 'video', 'phase2')
    task_end(f"Phase 2 — Fine-Tuning (Unfreezing Last {FINE_TUNE_LAYERS} Layers)", t)

    # ── Test evaluation ──
    run_test_evaluation(model, X_test, y_test, 'video')

    logger.info(f"\nVideo model saved to: {VIDEO_MODEL_PATH}")
    task_end("VIDEO MODEL TRAINING (Full Pipeline)", t_total)
    return history_ft


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Train Deepfake Detection Models (GPU-Optimized, 3-Phase Pipeline)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Pipeline:
  1. TRAINING  — Trains model, shows per-epoch metrics, stops on convergence
  2. TESTING   — Evaluates on held-out test set (never seen during training)
  3. CONSUMER  — Run: streamlit run app.py (upload media for live inference)

Examples:
  python train.py --mode image     Train image detector
  python train.py --mode audio     Train audio detector
  python train.py --mode video     Train video detector
  python train.py --mode all       Train all detectors

After training, run evaluation on saved test data:
  python evaluate.py --mode image
        """
    )
    parser.add_argument(
        '--mode', type=str, required=True,
        choices=['image', 'audio', 'video', 'all'],
        help='Which model to train'
    )

    args = parser.parse_args()

    # Show system info
    t_sys = task_start("System Initialization")
    log_gpu_info()
    logger.info(f"TensorFlow: {tf.__version__}")
    logger.info(f"Mixed Precision: {tf.keras.mixed_precision.global_policy().name}")
    logger.info(f"XLA JIT: {tf.config.optimizer.get_jit()}")
    logger.info(f"Data Split: Train {1-VALIDATION_SPLIT-TEST_SPLIT:.0%} / Val {VALIDATION_SPLIT:.0%} / Test {TEST_SPLIT:.0%}")
    logger.info(f"Default Epochs: {EPOCHS} (Phase 1) / {FINE_TUNE_EPOCHS} (Phase 2)")
    logger.info(f"Early Stopping Patience: {EARLY_STOPPING_PATIENCE} (monitors val_auc)")
    logger.info(f"Overfitting Prevention: GaussianNoise, MaxNorm, L2, Dropout, "
                f"Gradient Clipping, Label Smoothing, Cosine Annealing, SWA")
    logger.info("")
    task_end("System Initialization", t_sys)

    start = time.time()

    if args.mode in ('image', 'all'):
        train_image_model()

    if args.mode in ('audio', 'all'):
        train_audio_model()

    if args.mode in ('video', 'all'):
        train_video_model()

    elapsed = time.time() - start

    t_done = task_start("Training Pipeline Complete")
    logger.info(f"Total time: {elapsed/60:.1f} minutes")
    logger.info(f"Results saved to: {RESULTS_DIR}")
    logger.info(f"TensorBoard: tensorboard --logdir {LOG_DIR}")
    logger.info(f"Consumer app: streamlit run app.py")
    task_end("Training Pipeline Complete", t_done)


if __name__ == '__main__':
    main()
