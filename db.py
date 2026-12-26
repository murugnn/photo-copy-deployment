"""Offline utility to download a video and extract high-quality face crops."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import yt_dlp
from mtcnn import MTCNN

DEFAULT_OUTPUT_FOLDER = os.path.join("static", "generic_face_database")


def download_hd_video(url: str, output_path: str = "temp_video.mp4", min_height: int = 720) -> bool:
    """Downloads a video from YouTube at >= min_height resolution when available."""
    print(f"Starting HD download for: {url}")
    ydl_opts = {
        "format": f"bestvideo[height>={min_height}][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": output_path,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print("Video download complete.")
        return True
    except Exception as exc:
        print(f"An error occurred during download: {exc}")
        return False


def create_high_quality_face_db(
    video_path: str,
    output_folder: str = DEFAULT_OUTPUT_FOLDER,
    frame_interval: int = 15,
    min_eye_distance: int = 40,
    padding_pixels: int = 30,
    jpeg_quality: int = 95,
) -> int:
    """Extracts clear face crops from a video into `output_folder`."""
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return 0

    detector = MTCNN()
    frame_count = 0
    saved_face_count = sum(
        1
        for name in os.listdir(output_folder)
        if os.path.isfile(os.path.join(output_folder, name))
    )
    total_faces_detected = 0

    print("Starting high-quality face extraction...")
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = detector.detect_faces(frame_rgb)
                total_faces_detected += len(faces)

                for face in faces:
                    if face.get("confidence", 0) < 0.98:
                        continue

                    keypoints = face["keypoints"]
                    eye_distance = float(
                        np.linalg.norm(
                            np.array(keypoints["left_eye"]) - np.array(keypoints["right_eye"])
                        )
                    )
                    if eye_distance < min_eye_distance:
                        continue

                    x, y, w, h = face["box"]
                    x1 = max(0, x - padding_pixels)
                    y1 = max(0, y - padding_pixels)
                    x2 = min(frame.shape[1], x + w + padding_pixels)
                    y2 = min(frame.shape[0], y + h + padding_pixels)
                    cropped_face = frame[y1:y2, x1:x2]
                    if cropped_face.size == 0:
                        continue

                    face_filename = os.path.join(output_folder, f"face_{saved_face_count}.jpg")
                    cv2.imwrite(
                        face_filename,
                        cropped_face,
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                    )
                    saved_face_count += 1

                print(
                    f"\rProcessed frame: {frame_count} | Detected: {total_faces_detected} | Saved: {saved_face_count}",
                    end="",
                )

            frame_count += 1
    finally:
        cap.release()

    print(f"\nExtraction complete. Database now has {saved_face_count} files.")
    return saved_face_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract face crops from a YouTube video.")
    parser.add_argument("url", help="YouTube video URL to download and extract faces from.")
    parser.add_argument("--output-folder", default=DEFAULT_OUTPUT_FOLDER)
    parser.add_argument("--frame-interval", type=int, default=15)
    parser.add_argument("--min-eye-distance", type=int, default=40)
    parser.add_argument("--padding", type=int, default=30)
    args = parser.parse_args()

    temp_video = "temp_video.mp4"
    if download_hd_video(args.url, temp_video):
        try:
            create_high_quality_face_db(
                video_path=temp_video,
                output_folder=args.output_folder,
                frame_interval=args.frame_interval,
                min_eye_distance=args.min_eye_distance,
                padding_pixels=args.padding,
            )
        finally:
            if os.path.exists(temp_video):
                os.remove(temp_video)


if __name__ == "__main__":
    main()
