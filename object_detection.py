"""
Real-time Object Detection using YOLOv8

This script performs real-time object detection on webcam feed using Ultralytics YOLOv8.
"""

import argparse
import logging
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO


def load_model(model_name: str = 'yolov8n.pt') -> YOLO:
    """
    Load the YOLO model.

    Args:
        model_name: Path or name of the YOLO model to load.

    Returns:
        Loaded YOLO model.
    """
    logging.info(f"Loading model: {model_name}")
    return YOLO(model_name)


def setup_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """
    Set up the camera capture.

    Args:
        camera_index: Index of the camera to use.

    Returns:
        VideoCapture object.

    Raises:
        RuntimeError: If camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {camera_index}.")
    logging.info(f"Camera opened at index {camera_index}")
    return cap


def detect_objects(model: YOLO, frame: np.ndarray) -> list:
    """
    Perform object detection on a frame.

    Args:
        model: Loaded YOLO model.
        frame: Input frame from camera.

    Returns:
        Detection results.
    """
    results = model(frame, verbose=False)
    return results


def annotate_frame(frame: np.ndarray, results: list) -> np.ndarray:
    """
    Annotate the frame with detection results and instructions.

    Args:
        frame: Original frame.
        results: Detection results.

    Returns:
        Annotated frame.
    """
    annotated = results[0].plot()
    cv2.putText(annotated, "Press 'q' to exit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return annotated


def print_detections(results: list, model: YOLO) -> None:
    """
    Print detection results to console.

    Args:
        results: Detection results.
        model: YOLO model for class names.
    """
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        print(f"Frame: {len(results[0].boxes)} detections")
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            print(f"  {model.names[cls]}: {conf:.2f}")


def main() -> None:
    """
    Main function to run the object detection loop.
    """
    parser = argparse.ArgumentParser(description="Real-time object detection using YOLOv8")
    parser.add_argument('--model', default='yolov8n.pt', help='YOLO model to use')
    parser.add_argument('--camera', type=int, default=0, help='Camera index')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    try:
        model = load_model(args.model)
        cap = setup_camera(args.camera)

        logging.info("Starting object detection loop. Press 'q' in the window to exit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                logging.error("Can't receive frame from camera. Exiting...")
                break

            results = detect_objects(model, frame)
            annotated_frame = annotate_frame(frame, results)
            print_detections(results, model)

            cv2.imshow('Object Detection', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                logging.info("Exit key pressed. Stopping...")
                break

    except Exception as e:
        logging.error(f"An error occurred: {e}")
    finally:
        if 'cap' in locals():
            cap.release()
        cv2.destroyAllWindows()
        logging.info("Resources released.")


if __name__ == "__main__":
    main()