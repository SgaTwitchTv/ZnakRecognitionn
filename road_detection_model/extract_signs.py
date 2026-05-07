from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import cv2
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_PATH = PROJECT_DIR / "Models" / "fine_tuned_yolov8s.pt"
DEFAULT_SOURCE_PATH = PROJECT_DIR / "test_images" / "test_film.mp4"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "sign_extraction"

SIGN_CLASS_NAMES = {
    "different traffic sign",
    "green traffic light",
    "pedestrian crossing",
    "prohibition sign",
    "red traffic light",
    "speed limit sign",
    "warning sign",
}

IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mov", ".mp4", ".mpeg", ".mpg", ".wmv"}


def normalize_class_name(name: str) -> str:
    return name.strip().lower().replace("-", " ").replace("_", " ")


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return PROJECT_DIR / candidate


def get_model_class_name(model: YOLO, class_id: int) -> str:
    names = model.names
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    return str(names[class_id])


def clamp_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    padding: int,
) -> tuple[int, int, int, int]:
    return (
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(width, x2 + padding),
        min(height, y2 + padding),
    )


def ensure_output_dirs(output_dir: Path) -> tuple[Path, Path]:
    crops_dir = output_dir / "crops"
    frames_dir = output_dir / "frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    return crops_dir, frames_dir


def draw_detection(
    frame,
    class_name: str,
    confidence: float,
    box: tuple[int, int, int, int],
) -> None:
    x1, y1, x2, y2 = box
    label = f"{class_name} {confidence:.2f}"
    color = (0, 255, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    text_width, text_height = text_size
    label_y1 = max(0, y1 - text_height - baseline - 6)
    label_y2 = max(text_height + baseline + 6, y1)

    cv2.rectangle(frame, (x1, label_y1), (x1 + text_width + 8, label_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y2 - baseline - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def iter_image_sources(source_path: Path) -> Iterable[Path]:
    if source_path.is_file():
        yield source_path
        return

    for path in sorted(source_path.iterdir()):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def process_frame(
    model: YOLO,
    frame,
    frame_index: int,
    source_name: str,
    selected_classes: set[str],
    confidence_threshold: float,
    padding: int,
    crops_dir: Path,
    rows: list[dict[str, str | int | float]],
) -> int:
    height, width = frame.shape[:2]
    crop_count = 0

    results = model(frame, conf=confidence_threshold, verbose=False)
    for result in results:
        for detection_index, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            class_name = get_model_class_name(model, class_id)
            normalized_class_name = normalize_class_name(class_name)

            if normalized_class_name not in selected_classes:
                continue

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0])
            crop_x1, crop_y1, crop_x2, crop_y2 = clamp_box(
                x1,
                y1,
                x2,
                y2,
                width,
                height,
                padding,
            )

            crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            if crop.size == 0:
                continue

            crop_filename = (
                f"{Path(source_name).stem}_frame_{frame_index:06d}_"
                f"{normalized_class_name.replace(' ', '_')}_{detection_index}.jpg"
            )
            crop_path = crops_dir / crop_filename
            cv2.imwrite(str(crop_path), crop)

            draw_detection(frame, class_name, confidence, (x1, y1, x2, y2))

            rows.append(
                {
                    "source": source_name,
                    "frame": frame_index,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "crop_path": str(crop_path),
                }
            )
            crop_count += 1

    return crop_count


def process_video(
    model: YOLO,
    source_path: Path,
    output_dir: Path,
    crops_dir: Path,
    frames_dir: Path,
    selected_classes: set[str],
    confidence_threshold: float,
    padding: int,
    frame_stride: int,
    max_frames: int | None,
    save_frames: bool,
    save_video: bool,
    show: bool,
    rows: list[dict[str, str | int | float]],
) -> int:
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None

    if save_video:
        annotated_video_path = output_dir / f"{source_path.stem}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(annotated_video_path), fourcc, fps, (width, height))

    processed_frames = 0
    total_crops = 0
    frame_index = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        if frame_index % frame_stride != 0:
            frame_index += 1
            continue

        crops_on_frame = process_frame(
            model=model,
            frame=frame,
            frame_index=frame_index,
            source_name=source_path.name,
            selected_classes=selected_classes,
            confidence_threshold=confidence_threshold,
            padding=padding,
            crops_dir=crops_dir,
            rows=rows,
        )

        if save_frames and crops_on_frame > 0:
            frame_path = frames_dir / f"{source_path.stem}_frame_{frame_index:06d}.jpg"
            cv2.imwrite(str(frame_path), frame)

        if writer is not None:
            writer.write(frame)

        if show:
            cv2.imshow("Sign extraction", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        total_crops += crops_on_frame
        processed_frames += 1
        frame_index += 1

        if max_frames is not None and processed_frames >= max_frames:
            break

    capture.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    return total_crops


def process_images(
    model: YOLO,
    source_path: Path,
    crops_dir: Path,
    frames_dir: Path,
    selected_classes: set[str],
    confidence_threshold: float,
    padding: int,
    save_frames: bool,
    show: bool,
    rows: list[dict[str, str | int | float]],
) -> int:
    total_crops = 0

    for image_index, image_path in enumerate(iter_image_sources(source_path)):
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        crops_on_frame = process_frame(
            model=model,
            frame=frame,
            frame_index=image_index,
            source_name=image_path.name,
            selected_classes=selected_classes,
            confidence_threshold=confidence_threshold,
            padding=padding,
            crops_dir=crops_dir,
            rows=rows,
        )

        if save_frames and crops_on_frame > 0:
            frame_path = frames_dir / f"{image_path.stem}_annotated.jpg"
            cv2.imwrite(str(frame_path), frame)

        if show:
            cv2.imshow("Sign extraction", frame)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break

        total_crops += crops_on_frame

    if show:
        cv2.destroyAllWindows()

    return total_crops


def write_detection_csv(output_dir: Path, rows: list[dict[str, str | int | float]]) -> Path:
    csv_path = output_dir / "detections.csv"
    fieldnames = [
        "source",
        "frame",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "crop_path",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect road signs with YOLO, draw bounding boxes, and save cropped sign images.",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the YOLO .pt model file.",
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE_PATH),
        help="Path to an input image, image folder, or video file.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where crops, annotated frames/video, and detections.csv will be saved.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=sorted(SIGN_CLASS_NAMES),
        help="Class names to crop. Hyphens, underscores, and case are normalized.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum YOLO confidence threshold.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=8,
        help="Extra pixels to include around each saved crop.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Process every Nth frame for videos.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of video frames to process.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Do not save an annotated video for video inputs.",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save annotated frames that contain at least one selected detection.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show detections in an OpenCV window while processing. Press q to quit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = resolve_path(args.model)
    source_path = resolve_path(args.source)
    output_dir = resolve_path(args.output)

    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be 1 or greater")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")
    if not source_path.exists():
        raise FileNotFoundError(f"Source path does not exist: {source_path}")

    selected_classes = {normalize_class_name(class_name) for class_name in args.classes}
    crops_dir, frames_dir = ensure_output_dirs(output_dir)
    rows: list[dict[str, str | int | float]] = []

    model = YOLO(str(model_path))
    source_suffix = source_path.suffix.lower()

    if source_path.is_dir() or source_suffix in IMAGE_EXTENSIONS:
        total_crops = process_images(
            model=model,
            source_path=source_path,
            crops_dir=crops_dir,
            frames_dir=frames_dir,
            selected_classes=selected_classes,
            confidence_threshold=args.conf,
            padding=args.padding,
            save_frames=args.save_frames,
            show=args.show,
            rows=rows,
        )
    elif source_suffix in VIDEO_EXTENSIONS:
        total_crops = process_video(
            model=model,
            source_path=source_path,
            output_dir=output_dir,
            crops_dir=crops_dir,
            frames_dir=frames_dir,
            selected_classes=selected_classes,
            confidence_threshold=args.conf,
            padding=args.padding,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
            save_frames=args.save_frames,
            save_video=not args.no_video,
            show=args.show,
            rows=rows,
        )
    else:
        raise ValueError(f"Unsupported source type: {source_path}")

    csv_path = write_detection_csv(output_dir, rows)

    print(f"Saved {total_crops} sign crops to: {crops_dir}")
    print(f"Saved detection metadata to: {csv_path}")
    if source_suffix in VIDEO_EXTENSIONS and not args.no_video:
        print(f"Saved annotated video to: {output_dir / f'{source_path.stem}_annotated.mp4'}")
    if args.save_frames:
        print(f"Saved annotated frames to: {frames_dir}")


if __name__ == "__main__":
    main()
