"""
Image Deepfake Detector
========================
InceptionResNetV2-based binary classifier for real vs. fake image detection.
Optimized for GPU training with mixed precision, label smoothing, and fine-tuning.
"""

import os
import sys
import numpy as np
import logging

import tensorflow as tf

from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense, Dropout, Input,
    BatchNormalization, GaussianNoise
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.constraints import MaxNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data.preprocessing import preprocess_image
from config import (
    IMAGE_MODEL_PATH, CLASS_LABELS, CONFIDENCE_THRESHOLD,
    LEARNING_RATE, LABEL_SMOOTHING, WEIGHT_DECAY,
    GRADIENT_CLIP_NORM, MAX_NORM_CONSTRAINT, NOISE_STDDEV
)

logger = logging.getLogger(__name__)


def build_image_model(input_shape=(299, 299, 3), weights='imagenet',
                      learning_rate=None, label_smoothing=None, weight_decay=None):
    """
    Build InceptionResNetV2-based image deepfake detector.

    Architecture (deeper, regularized):
        InceptionResNetV2 (frozen) → GlobalAveragePooling2D →
        Dense(1024) → BN → Dropout(0.5) →
        Dense(512)  → BN → Dropout(0.4) →
        Dense(256)  → BN → Dropout(0.3) →
        Dense(1, Sigmoid)  [float32 output for mixed precision]

    Args:
        input_shape: (H, W, C) input dimensions
        weights: 'imagenet' for transfer learning, None for random init
        learning_rate: optimizer LR (defaults to config value)
        label_smoothing: smoothing factor for loss (defaults to config value)
        weight_decay: L2 regularization strength (defaults to config value)

    Returns:
        Compiled Keras model
    """
    lr = learning_rate or LEARNING_RATE
    ls = label_smoothing if label_smoothing is not None else LABEL_SMOOTHING
    wd = weight_decay or WEIGHT_DECAY
    mn = MAX_NORM_CONSTRAINT

    # Base model — InceptionResNetV2 pretrained on ImageNet
    base_model = InceptionResNetV2(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False  # Freeze for transfer learning (Phase 1)

    # Deeper classification head with BatchNorm + L2 regularization
    inputs = Input(shape=input_shape)
    # GaussianNoise injection — acts as a regularizer during training only
    x = GaussianNoise(NOISE_STDDEV)(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)

    x = Dense(1024, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn), name='fc1')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    x = Dense(512, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn), name='fc2')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)

    x = Dense(256, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn), name='fc3')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # float32 output ensures numerical stability with mixed precision
    outputs = Dense(1, activation='sigmoid', dtype='float32', name='prediction')(x)

    model = Model(inputs=inputs, outputs=outputs, name='image_deepfake_detector')

    model.compile(
        optimizer=Adam(learning_rate=lr, clipnorm=GRADIENT_CLIP_NORM),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=ls),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    logger.info(f"Image model built — {model.count_params():,} parameters")
    return model


def unfreeze_for_fine_tuning(model, num_layers_to_unfreeze=100, fine_tune_lr=1e-5):
    """
    Unfreeze the last N layers of the base model for fine-tuning (Phase 2).
    This is the key technique that pushes accuracy from good → excellent.

    Args:
        model: compiled Keras model
        num_layers_to_unfreeze: how many layers to unfreeze from the end
        fine_tune_lr: lower learning rate for fine-tuning

    Returns:
        Recompiled model with unfrozen layers
    """
    # Find the InceptionResNetV2 base inside the model
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and 'inception' in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        logger.warning("Could not find InceptionResNetV2 base for fine-tuning")
        return model

    # Unfreeze last N layers
    base_model.trainable = True
    total_layers = len(base_model.layers)
    for layer in base_model.layers[:max(0, total_layers - num_layers_to_unfreeze)]:
        layer.trainable = False

    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    logger.info(f"Fine-tuning: unfroze {unfrozen}/{total_layers} base layers")

    # Recompile with lower LR
    model.compile(
        optimizer=Adam(learning_rate=fine_tune_lr, clipnorm=GRADIENT_CLIP_NORM),
        loss=model.loss,
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    return model


def load_image_model(model_path):
    """Load a trained image detection model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train the model first using: python train.py --mode image"
        )
    model = load_model(model_path)
    logger.info(f"Loaded image model from {model_path}")
    return model


def predict_image(image_input, model=None, model_path=None):
    """
    Predict whether an image is real or fake.

    Args:
        image_input: file path, numpy array, or file-like object
        model: pre-loaded Keras model (optional)
        model_path: path to saved model (used if model is None)

    Returns:
        dict with keys: 'label', 'confidence', 'fake_probability'
    """
    if model is None:
        path = model_path or IMAGE_MODEL_PATH
        model = load_image_model(path)

    # Preprocess
    processed = preprocess_image(image_input)

    # Predict
    prediction = model.predict(processed, verbose=0)[0][0]

    label = "FAKE" if prediction >= CONFIDENCE_THRESHOLD else "REAL"
    confidence = prediction if prediction >= 0.5 else 1 - prediction

    return {
        'label': label,
        'confidence': float(confidence),
        'fake_probability': float(prediction),
        'real_probability': float(1 - prediction),
    }
