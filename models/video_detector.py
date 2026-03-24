"""
Video Deepfake Detector
========================
InceptionResNetV2 + Bidirectional LSTM for temporal deepfake detection.
Optimized for GPU training with attention mechanism and fine-tuning support.
"""

import os
import sys
import numpy as np
import logging

import tensorflow as tf
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import (
    Input, TimeDistributed, GlobalAveragePooling2D,
    LSTM, Bidirectional, Dense, Dropout, BatchNormalization,
    Attention, Concatenate, GlobalAveragePooling1D, GaussianNoise
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.constraints import MaxNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data.preprocessing import preprocess_video, preprocess_image, extract_frames
from config import (
    VIDEO_MODEL_PATH, CONFIDENCE_THRESHOLD, VIDEO_NUM_FRAMES,
    LEARNING_RATE, LABEL_SMOOTHING, WEIGHT_DECAY,
    GRADIENT_CLIP_NORM, MAX_NORM_CONSTRAINT, NOISE_STDDEV
)

logger = logging.getLogger(__name__)


def build_video_model(num_frames=20, frame_shape=(299, 299, 3), weights='imagenet',
                      learning_rate=None, label_smoothing=None, weight_decay=None):
    """
    Build InceptionResNetV2 + Bidirectional LSTM video deepfake detector
    with self-attention for temporal modeling.

    Architecture:
        TimeDistributed(InceptionResNetV2 → GlobalAvgPool) →
        Bidirectional(LSTM(128, return_sequences=True)) →
        Self-Attention →
        Dense(512) → BN → Dropout(0.5) →
        Dense(256) → BN → Dropout(0.4) →
        Dense(1, Sigmoid)

    Args:
        num_frames: number of frames in the input sequence
        frame_shape: (H, W, C) per-frame dimensions
        weights: 'imagenet' for transfer learning

    Returns:
        Compiled Keras model
    """
    lr = learning_rate or LEARNING_RATE
    ls = label_smoothing if label_smoothing is not None else LABEL_SMOOTHING
    wd = weight_decay or WEIGHT_DECAY
    mn = MAX_NORM_CONSTRAINT

    # Per-frame feature extractor
    base_model = InceptionResNetV2(
        weights=weights,
        include_top=False,
        input_shape=frame_shape
    )
    base_model.trainable = False

    # Frame → feature vector
    frame_input = Input(shape=frame_shape)
    x = base_model(frame_input, training=False)
    x = GlobalAveragePooling2D()(x)
    feature_extractor = Model(inputs=frame_input, outputs=x, name='frame_feature_extractor')

    # Sequence model
    sequence_input = Input(shape=(num_frames, *frame_shape))
    # GaussianNoise injection — acts as a regularizer during training only
    noisy_input = GaussianNoise(NOISE_STDDEV)(sequence_input)
    features = TimeDistributed(feature_extractor)(noisy_input)

    # Bidirectional LSTM captures forward + backward temporal patterns
    lstm_out = Bidirectional(
        LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2)
    )(features)

    # Self-attention: let the model focus on the most suspicious frames
    attention_out = Attention()([lstm_out, lstm_out])

    # Combine attention output with LSTM output
    x = Concatenate()([lstm_out, attention_out])
    x = GlobalAveragePooling1D()(x)

    # Classification head
    x = Dense(512, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    x = Dense(256, activation='relu', kernel_regularizer=l2(wd),
              kernel_constraint=MaxNorm(mn))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)

    outputs = Dense(1, activation='sigmoid', dtype='float32', name='prediction')(x)

    model = Model(inputs=sequence_input, outputs=outputs, name='video_deepfake_detector')

    model.compile(
        optimizer=Adam(learning_rate=lr, clipnorm=GRADIENT_CLIP_NORM),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=ls),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    logger.info(f"Video model built — {model.count_params():,} parameters")
    return model


def unfreeze_for_fine_tuning(model, num_layers_to_unfreeze=100, fine_tune_lr=1e-5):
    """
    Unfreeze the last N layers of the InceptionResNetV2 base for fine-tuning.

    Args:
        model: compiled Keras model
        num_layers_to_unfreeze: layers to unfreeze from the end
        fine_tune_lr: lower learning rate for fine-tuning

    Returns:
        Recompiled model with unfrozen layers
    """
    # Find the feature extractor → InceptionResNetV2
    feature_extractor = None
    for layer in model.layers:
        if isinstance(layer, TimeDistributed):
            feature_extractor = layer.layer
            break

    if feature_extractor is None:
        logger.warning("Could not find feature extractor for fine-tuning")
        return model

    # Find InceptionResNetV2 inside the feature extractor
    base_model = None
    for layer in feature_extractor.layers:
        if isinstance(layer, tf.keras.Model) and 'inception' in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        logger.warning("Could not find InceptionResNetV2 base for fine-tuning")
        return model

    base_model.trainable = True
    total_layers = len(base_model.layers)
    for layer in base_model.layers[:max(0, total_layers - num_layers_to_unfreeze)]:
        layer.trainable = False

    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    logger.info(f"Video fine-tuning: unfroze {unfrozen}/{total_layers} base layers")

    model.compile(
        optimizer=Adam(learning_rate=fine_tune_lr, clipnorm=GRADIENT_CLIP_NORM),
        loss=model.loss,
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    return model


def load_video_model(model_path):
    """Load a trained video detection model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train the model first using: python train.py --mode video"
        )
    model = load_model(model_path)
    logger.info(f"Loaded video model from {model_path}")
    return model


def predict_video(video_input, model=None, model_path=None):
    """
    Predict whether a video is real or fake.

    Args:
        video_input: file path or file-like object
        model: pre-loaded Keras model (optional)
        model_path: path to saved model (used if model is None)

    Returns:
        dict with keys: 'label', 'confidence', 'fake_probability'
    """
    if model is None:
        path = model_path or VIDEO_MODEL_PATH
        model = load_video_model(path)

    # Preprocess full video sequence
    processed = preprocess_video(video_input, num_frames=VIDEO_NUM_FRAMES)

    # Overall prediction
    prediction = model.predict(processed, verbose=0)[0][0]

    label = "FAKE" if prediction >= CONFIDENCE_THRESHOLD else "REAL"
    confidence = prediction if prediction >= 0.5 else 1 - prediction

    return {
        'label': label,
        'confidence': float(confidence),
        'fake_probability': float(prediction),
        'real_probability': float(1 - prediction),
    }
