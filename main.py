import csv
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import gradio as gr
from deepface import DeepFace

PROJECT_NAME = "Smart Dataset Generator for Emotion Recognition in Videos"
VERSION = "v4.0"

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"
DATASET_DIR = OUTPUT_DIR / "dataset"
METADATA_FILE = OUTPUT_DIR / "metadata.csv"

# OpenCV Haar cascade for face detection
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def ensure_output_structure() -> None:
    """Create output directories and metadata file if they do not exist."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(exist_ok=True)

    if not METADATA_FILE.exists():
        with open(METADATA_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "video_name",
                    "frame_index",
                    "saved_image",
                    "emotion",
                    "confidence",
                    "face_x",
                    "face_y",
                    "face_w",
                    "face_h",
                ]
            )


def append_metadata(
    video_name: str,
    frame_index: int,
    saved_image: str,
    emotion: str,
    confidence: float,
    face_box: Tuple[int, int, int, int],
) -> None:
    """Append one processed result to metadata.csv."""
    x, y, w, h = face_box

    with open(METADATA_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                video_name,
                frame_index,
                saved_image,
                emotion,
                f"{confidence:.2f}",
                x,
                y,
                w,
                h,
            ]
        )


def detect_largest_face(frame, min_face_size: int) -> Optional[Tuple[int, int, int, int]]:
    """Detect faces in a frame and return the largest one."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
    )

    if len(faces) == 0:
        return None

    largest_face = max(faces, key=lambda box: box[2] * box[3])
    return tuple(int(v) for v in largest_face)


def predict_emotion(face_img, detector_backend: str = "opencv") -> Optional[Tuple[str, float]]:
    """Predict emotion using DeepFace and return dominant emotion with confidence."""
    try:
        result = DeepFace.analyze(
            face_img,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend=detector_backend,
            silent=True,
        )

        if isinstance(result, list):
            result = result[0]

        emotion = result["dominant_emotion"]
        confidence = float(result["emotion"][emotion])

        return emotion, confidence

    except Exception:
        return None


def get_next_filename(emotion: str) -> Path:
    """Generate the next sequential filename in the corresponding emotion folder."""
    emotion_dir = DATASET_DIR / emotion
    emotion_dir.mkdir(exist_ok=True)

    existing_files = list(emotion_dir.glob("*.jpg"))
    next_index = len(existing_files) + 1
    return emotion_dir / f"{emotion}_{next_index:04d}.jpg"


def emotion_count(emotion: str) -> int:
    """Count existing saved images for one emotion folder."""
    emotion_dir = DATASET_DIR / emotion
    if not emotion_dir.exists():
        return 0
    return len(list(emotion_dir.glob("*.jpg")))


def summarize_dataset() -> str:
    """Build a text summary of the generated dataset."""
    if not DATASET_DIR.exists():
        return "No dataset generated yet."

    total = 0
    lines = []

    for emotion_dir in sorted(DATASET_DIR.iterdir()):
        if emotion_dir.is_dir():
            count = len(list(emotion_dir.glob("*.jpg")))
            total += count
            lines.append(f"{emotion_dir.name}: {count}")

    lines.append(f"\nTotal saved images: {total}")
    lines.append(f"Metadata file: {METADATA_FILE}")

    return "\n".join(lines)


def process_videos(
    video_files,
    frame_skip: int,
    confidence_threshold: float,
    min_face_size: int,
    max_saved_per_emotion: int,
    detector_backend: str,
):
    """
    Main processing function.
    Receives uploaded videos and system parameters, then generates dataset output.
    """
    ensure_output_structure()

    if not video_files:
        yield "No video files selected.", "No dataset generated yet."
        return

    log_lines = [
        f"{PROJECT_NAME} ({VERSION})",
        f"Detector backend: {detector_backend}",
        f"Frame skip: {frame_skip}",
        f"Confidence threshold: {confidence_threshold:.0f}%",
        f"Minimum face size: {min_face_size}",
        f"Max saved per emotion: {max_saved_per_emotion}",
        "",
        "Starting dataset generation...",
        "",
    ]

    for video in video_files:
        video_path = Path(video)
        log_lines.append(f"Processing video: {video_path.name}")

        if not video_path.exists():
            log_lines.append(f"[ERROR] File not found: {video_path}")
            yield "\n".join(log_lines), summarize_dataset()
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            log_lines.append(f"[ERROR] Could not open video: {video_path.name}")
            yield "\n".join(log_lines), summarize_dataset()
            continue

        frame_index = 0
        processed_frames = 0
        detected_faces = 0
        saved_images = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_index += 1

            if frame_index % frame_skip != 0:
                continue

            processed_frames += 1

            face_box = detect_largest_face(frame, min_face_size)
            if face_box is None:
                continue

            x, y, w, h = face_box
            detected_faces += 1

            face_img = frame[y:y + h, x:x + w]
            if face_img.size == 0:
                continue

            prediction = predict_emotion(face_img, detector_backend)
            if prediction is None:
                continue

            emotion, confidence = prediction

            # DeepFace emotion confidence is usually in percentage form
            if confidence < confidence_threshold:
                continue

            if emotion_count(emotion) >= max_saved_per_emotion:
                continue

            save_path = get_next_filename(emotion)
            success = cv2.imwrite(str(save_path), face_img)

            if success:
                saved_images += 1

                append_metadata(
                    video_name=video_path.name,
                    frame_index=frame_index,
                    saved_image=str(save_path.relative_to(PROJECT_DIR)),
                    emotion=emotion,
                    confidence=confidence,
                    face_box=face_box,
                )

                log_lines.append(
                    f"[SAVED] {save_path.name} | emotion={emotion} | confidence={confidence:.2f}%"
                )

                # Update UI periodically
                if saved_images % 5 == 0:
                    yield "\n".join(log_lines), summarize_dataset()

        cap.release()

        log_lines.append(f"Finished processing: {video_path.name}")
        log_lines.append(f" - Frames checked: {processed_frames}")
        log_lines.append(f" - Faces detected: {detected_faces}")
        log_lines.append(f" - Images saved: {saved_images}")
        log_lines.append("")

        yield "\n".join(log_lines), summarize_dataset()

    log_lines.append("Dataset generation completed successfully.")
    yield "\n".join(log_lines), summarize_dataset()


def open_output_folder() -> str:
    """Open the output folder in file explorer."""
    ensure_output_structure()
    try:
        os.startfile(OUTPUT_DIR)
        return f"Opened output folder:\n{OUTPUT_DIR}"
    except Exception:
        return f"Output folder path:\n{OUTPUT_DIR}"


def open_metadata_file() -> str:
    """Open the metadata file."""
    ensure_output_structure()
    try:
        os.startfile(METADATA_FILE)
        return f"Opened metadata file:\n{METADATA_FILE}"
    except Exception:
        return f"Metadata file path:\n{METADATA_FILE}"


with gr.Blocks(
    title=PROJECT_NAME,
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
    ),
) as demo:
    gr.Markdown(
        f"""
# {PROJECT_NAME}
### Version {VERSION}

This software system enables users to import one or multiple video files, configure processing parameters, automatically detect facial emotions, and generate a structured dataset with metadata for future analysis or model training.

**Supported formats:** MP4, AVI, MOV, MKV
"""
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.File(
                label="Import Video File(s)",
                file_count="multiple",
                file_types=[".mp4", ".avi", ".mov", ".mkv"],
            )

            detector_backend = gr.Dropdown(
                choices=["opencv"],
                value="opencv",
                label="Emotion Detection Backend",
                info="Current implementation uses OpenCV-based face detection with DeepFace emotion analysis.",
            )

            frame_skip = gr.Slider(
                minimum=1,
                maximum=30,
                value=10,
                step=1,
                label="Frame Skip",
            )

            confidence_threshold = gr.Slider(
                minimum=0,
                maximum=100,
                value=70,
                step=1,
                label="Confidence Threshold",
            )

            min_face_size = gr.Slider(
                minimum=20,
                maximum=300,
                value=80,
                step=5,
                label="Minimum Face Size",
            )

            max_saved = gr.Slider(
                minimum=10,
                maximum=1000,
                value=500,
                step=10,
                label="Max Saved per Emotion",
            )

            with gr.Row():
                run_btn = gr.Button("Generate Dataset", variant="primary")
                open_btn = gr.Button("Open Output Folder")
                meta_btn = gr.Button("Open Metadata")

        with gr.Column(scale=1):
            log_output = gr.Textbox(
                label="Processing Log",
                lines=18,
            )
            summary_output = gr.Textbox(
                label="Dataset Summary",
                lines=12,
            )

    gr.Markdown(
        """
### Functional Workflow
1. Import one or more videos  
2. Configure processing parameters  
3. Run automatic emotion dataset generation  
4. Export structured dataset and metadata  
"""
    )

    run_btn.click(
        fn=process_videos,
        inputs=[
            video_input,
            frame_skip,
            confidence_threshold,
            min_face_size,
            max_saved,
            detector_backend,
        ],
        outputs=[log_output, summary_output],
    )

    open_btn.click(
        fn=open_output_folder,
        outputs=summary_output,
    )

    meta_btn.click(
        fn=open_metadata_file,
        outputs=summary_output,
    )


if __name__ == "__main__":
    ensure_output_structure()
    demo.launch(inbrowser=True)