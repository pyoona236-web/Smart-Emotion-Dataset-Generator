# Smart Dataset Generator for Emotion Recognition in Videos

This project implements a smart dataset generator for facial emotion recognition using deep learning.

The system processes video input, extracts frames, detects faces, predicts emotions, and automatically organizes the results into a structured dataset.

## Features

- Video frame extraction
- Face detection from video frames
- Emotion prediction using DeepFace
- Automatic dataset generation (emotion-based folders)
- Metadata logging (CSV file with labels and confidence scores)

## Technologies

- Python
- OpenCV
- DeepFace
- TensorFlow

## How to Run

1. Install dependencies:

pip install -r requirements.txt

2. Run the program:

python main.py

3. Place your video inside the `videos` folder before running.

## Output

- Cropped face images stored in folders by emotion (happy, sad, etc.)
- Metadata file (`metadata.csv`) containing:
  - Frame number
  - Detected emotion
  - Confidence score

## Project Title

Smart Dataset Generator for Emotion Recognition in Videos


## 📸 Application Screenshots

The following screenshots demonstrate the application's interface, emotion detection process, and generated dataset output.

### Main Application Interface
![Main Application Interface](screenshots/main-interface.png)

### Emotion Detection
![Emotion Detection](screenshots/emotion-detection.png)

### Generated Dataset
![Generated Dataset](screenshots/generated-dataset.png)

## 🎥 Video Demonstration

A short video demonstrating the Smart Emotion Dataset Generator in action:

[▶ Download and Watch the Demo Video](./video%20demo.mp4)
