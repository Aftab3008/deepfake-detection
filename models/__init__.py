"""Deepfake Detection Models Package"""
from .image_detector import build_image_model, predict_image
from .audio_detector import build_audio_model, predict_audio
from .video_detector import build_video_model, predict_video
