"""
Dataset Setup Script
=====================
Creates the expected directory structure and provides instructions
for downloading deepfake detection datasets.

Usage:
    python setup_dataset.py
    python setup_dataset.py --generate-samples
"""

import os
import sys
import time
import argparse
import logging

import cv2
import numpy as np
import soundfile as sf
from PIL import Image

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('setup_dataset')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")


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


def create_directory_structure():
    """Create the expected dataset directory layout."""
    dirs = [
        os.path.join(DATASET_DIR, "images", "real"),
        os.path.join(DATASET_DIR, "images", "fake"),
        os.path.join(DATASET_DIR, "audio", "real"),
        os.path.join(DATASET_DIR, "audio", "fake"),
        os.path.join(DATASET_DIR, "videos", "real"),
        os.path.join(DATASET_DIR, "videos", "fake"),
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)
        logger.info(f"  ✓ Created: {os.path.relpath(d, BASE_DIR)}")


def generate_sample_images(count=10):
    """Generate small synthetic sample images for pipeline testing."""
    logger.info(f"\n📸 Generating {count * 2} sample images...")

    for label in ['real', 'fake']:
        output_dir = os.path.join(DATASET_DIR, "images", label)
        for i in range(count):
            # Create a simple synthetic image
            img_array = np.random.randint(0, 255, (299, 299, 3), dtype=np.uint8)

            if label == 'fake':
                # Add some artificial artifacts to "fake" images
                img_array[100:200, 100:200, 0] = 255  # Red square artifact
                img_array = (img_array * 0.8).astype(np.uint8)  # Slight dimming

            img = Image.fromarray(img_array)
            img.save(os.path.join(output_dir, f"sample_{label}_{i:04d}.jpg"))

    logger.info(f"  ✓ Saved to dataset/images/real/ and dataset/images/fake/")


def generate_sample_audio(count=10):
    """Generate small synthetic sample audio files for pipeline testing."""
    logger.info(f"\nGenerating {count * 2} sample audio files...")

    sr = 22050
    duration = 5  # seconds

    for label in ['real', 'fake']:
        output_dir = os.path.join(DATASET_DIR, "audio", label)
        for i in range(count):
            # Generate synthetic audio
            t = np.linspace(0, duration, sr * duration, endpoint=False)

            if label == 'real':
                # Simple sine wave with noise
                audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))
            else:
                # Distorted signal for "fake"
                audio = 0.3 * np.sin(2 * np.pi * 440 * t)
                audio += 0.2 * np.sin(2 * np.pi * 880 * t)  # Harmonic
                audio += 0.15 * np.random.randn(len(t))
                # Add glitch
                glitch_start = np.random.randint(0, len(audio) - sr)
                audio[glitch_start:glitch_start + sr // 10] *= 3

            audio = np.clip(audio, -1, 1).astype(np.float32)
            sf.write(os.path.join(output_dir, f"sample_{label}_{i:04d}.wav"), audio, sr)

    logger.info(f"  ✓ Saved to dataset/audio/real/ and dataset/audio/fake/")


def generate_sample_videos(count=5):
    """Generate small synthetic sample videos for pipeline testing."""
    logger.info(f"\nGenerating {count * 2} sample videos...")

    fps = 25
    duration = 2  # seconds
    frame_size = (299, 299)

    for label in ['real', 'fake']:
        output_dir = os.path.join(DATASET_DIR, "videos", label)
        for i in range(count):
            video_path = os.path.join(output_dir, f"sample_{label}_{i:04d}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, fps, frame_size)

            for f in range(fps * duration):
                frame = np.random.randint(50, 200, (*frame_size, 3), dtype=np.uint8)

                if label == 'fake':
                    # Add moving artifact
                    x = int(50 + 100 * np.sin(f / 5))
                    cv2.rectangle(frame, (x, 100), (x + 80, 180), (0, 0, 255), -1)

                # Draw a face-like circle so face detection has something to find
                cv2.circle(frame, (150, 130), 60, (200, 180, 160), -1)
                cv2.circle(frame, (130, 115), 8, (0, 0, 0), -1)   # Left eye
                cv2.circle(frame, (170, 115), 8, (0, 0, 0), -1)   # Right eye
                cv2.ellipse(frame, (150, 155), (25, 12), 0, 0, 180, (0, 0, 0), 2)  # Mouth

                out.write(frame)

            out.release()

    logger.info(f"  ✓ Saved to dataset/videos/real/ and dataset/videos/fake/")


def print_download_instructions():
    """Print instructions for downloading real datasets."""
    instructions = """
╔══════════════════════════════════════════════════════════════════╗
║                  DATASET DOWNLOAD INSTRUCTIONS                   ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  1. FaceForensics++ (Recommended)                                ║
║     URL: https://github.com/ondyari/FaceForensics                ║
║     - Contains real & manipulated face videos                    ║
║     - Multiple manipulation methods (Deepfakes, Face2Face, etc.) ║
║     - Requires filling out a Google Form for access              ║
║                                                                  ║
║  2. Kaggle Deepfake Detection Challenge                          ║
║     URL: https://www.kaggle.com/c/deepfake-detection-challenge   ║
║     - Large-scale video dataset                                  ║
║     - Requires Kaggle account                                    ║
║     - Run: kaggle competitions download -c deepfake-detection... ║
║                                                                  ║
║  3. Celeb-DF                                                     ║
║     URL: https://github.com/yuezunli/celeb-deepfakeforensics     ║
║     - High-quality celebrity deepfake videos                     ║
║     - Covers face swapping techniques                            ║
║                                                                  ║
║  4. ASVspoof (for Audio)                                         ║
║     URL: https://www.asvspoof.org/                               ║
║     - Audio spoofing / deepfake audio dataset                    ║
║     - Useful for training the audio detector                     ║
║                                                                  ║
║  After downloading, organize files into:                         ║
║    dataset/images/real/     dataset/images/fake/                 ║
║    dataset/audio/real/      dataset/audio/fake/                  ║
║    dataset/videos/real/     dataset/videos/fake/                 ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(instructions)


def main():
    parser = argparse.ArgumentParser(description='Setup dataset for deepfake detection')
    parser.add_argument(
        '--generate-samples', action='store_true',
        help='Generate small synthetic sample data for testing the pipeline'
    )

    args = parser.parse_args()

    t = task_start("Creating Dataset Directory Structure")
    print("\nSetting up dataset directory structure...\n")
    create_directory_structure()
    task_end("Creating Dataset Directory Structure", t)

    if args.generate_samples:
        print("\nGenerating synthetic sample data for pipeline testing...\n")

        t = task_start("Generating Sample Images")
        generate_sample_images()
        task_end("Generating Sample Images", t)

        t = task_start("Generating Sample Audio")
        generate_sample_audio()
        task_end("Generating Sample Audio", t)

        t = task_start("Generating Sample Videos")
        generate_sample_videos()
        task_end("Generating Sample Videos", t)

        print("\nSample data generated! You can now test the pipeline with:")
        print("   python train.py --mode image")
        print("   python train.py --mode audio")
        print("   python train.py --mode video")
    else:
        print_download_instructions()
        print("To generate small synthetic samples for testing:")
        print("   python setup_dataset.py --generate-samples\n")


if __name__ == '__main__':
    main()
