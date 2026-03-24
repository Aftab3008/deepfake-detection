"""
Audio Deepfake Detector
========================
1D CNN on MFCC features for real vs. fake audio classification.
Optimized for GPU training with deeper architecture and regularization.
"""

import os
import sys
import numpy as np
import logging

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, GlobalAveragePooling1D,
    Dense, Dropout, BatchNormalization, SpatialDropout1D,
    Add, Activation, GaussianNoise
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.constraints import MaxNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data.preprocessing import preprocess_audio
from config import (
    AUDIO_MODEL_PATH, CONFIDENCE_THRESHOLD,
    LEARNING_RATE, LABEL_SMOOTHING, WEIGHT_DECAY,
    GRADIENT_CLIP_NORM, MAX_NORM_CONSTRAINT, NOISE_STDDEV
)

logger = logging.getLogger(__name__)


def _conv_block(x, filters, kernel_size, weight_decay, pool=True):
    """Reusable Conv1D → BN → ReLU → optional MaxPool block."""
    x = Conv1D(filters, kernel_size=kernel_size, padding='same',
               kernel_regularizer=l2(weight_decay))(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    if pool:
        x = MaxPooling1D(pool_size=2)(x)
    return x


def build_audio_model(input_shape=None, n_mfcc=40, sr=22050, duration=5,
                      learning_rate=None, label_smoothing=None, weight_decay=None):
    """
    Build deeper 1D CNN for audio deepfake detection on MFCC features.

    Architecture (5 conv blocks with residual connection):
        Conv1D(64)  → BN → ReLU → MaxPool →
        Conv1D(128) → BN → ReLU → MaxPool →
        Conv1D(128) → BN → ReLU (residual) →
        Conv1D(256) → BN → ReLU → MaxPool →
        Conv1D(512) → BN → ReLU → GlobalAvgPool →
        Dense(512) → BN → Dropout(0.5) →
        Dense(256) → BN → Dropout(0.4) →
        Dense(128) → BN → Dropout(0.3) →
        Dense(1, Sigmoid)

    Args:
        input_shape: (n_frames, n_mfcc) — auto-computed if None
        n_mfcc: number of MFCC coefficients
        sr: sample rate
        duration: audio clip duration in seconds

    Returns:
        Compiled Keras model
    """
    lr = learning_rate or LEARNING_RATE
    ls = label_smoothing if label_smoothing is not None else LABEL_SMOOTHING
    wd = weight_decay or WEIGHT_DECAY
    mn = MAX_NORM_CONSTRAINT

    if input_shape is None:
        n_frames = int(sr * duration / 512) + 1
        input_shape = (n_frames, n_mfcc)

    inputs = Input(shape=input_shape)

    # GaussianNoise injection — acts as a regularizer during training only
    x = GaussianNoise(NOISE_STDDEV)(inputs)

    # Spatial dropout on input features (regularization for sequential data)
    x = SpatialDropout1D(0.1)(x)

    # Block 1
    x = _conv_block(x, 64, 7, wd, pool=True)

    # Block 2
    x = _conv_block(x, 128, 5, wd, pool=True)

    # Block 3 with residual
    residual = x
    x = _conv_block(x, 128, 3, wd, pool=False)
    x = Add()([x, residual])  # Residual connection

    # Block 4
    x = _conv_block(x, 256, 3, wd, pool=True)

    # Block 5
    x = Conv1D(512, kernel_size=3, padding='same', kernel_regularizer=l2(wd))(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = GlobalAveragePooling1D()(x)

    # Deeper classification head
    x = Dense(512, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    x = Dense(256, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)

    x = Dense(128, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    outputs = Dense(1, activation='sigmoid', dtype='float32', name='prediction')(x)

    model = Model(inputs=inputs, outputs=outputs, name='audio_deepfake_detector')

    model.compile(
        optimizer=Adam(learning_rate=lr, clipnorm=GRADIENT_CLIP_NORM),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=ls),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    logger.info(f"Audio model built — {model.count_params():,} parameters")
    return model


def load_audio_model(model_path):
    """Load a trained audio detection model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train the model first using: python train.py --mode audio"
        )
    model = load_model(model_path)
    logger.info(f"Loaded audio model from {model_path}")
    return model


def predict_audio(audio_input, model=None, model_path=None):
    """
    Predict whether an audio file is real or fake.

    Args:
        audio_input: file path or file-like object
        model: pre-loaded Keras model (optional)
        model_path: path to saved model (used if model is None)

    Returns:
        dict with keys: 'label', 'confidence', 'fake_probability'
    """
    if model is None:
        path = model_path or AUDIO_MODEL_PATH
        model = load_audio_model(path)

    # Preprocess
    processed = preprocess_audio(audio_input)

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
