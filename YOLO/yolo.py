from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import os
import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR.parent / "1.mp4"
OUTPUT_DIR = BASE_DIR / "image"
FACE_MODEL_PATH = BASE_DIR / "yolov8n-face.pt"
SEG_MODEL_PATH = BASE_DIR / "yolov8n-seg.pt"
ULTRALYTICS_CONFIG_DIR = BASE_DIR / ".ultralytics"

DETECT_CONF = 0.35
SEG_CONF = 0.25
SAVE_INTERVAL = 5
WINDOW_NAME = "YOLO Face Detection"
SHOW_WINDOW = False


def ensure_paths() -> None:
    """创建输出目录并校验输入视频。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ULTRALYTICS_CONFIG_DIR)
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"未找到输入视频: {VIDEO_PATH}")


def load_models():
    """加载人脸检测模型和分割模型。"""
    from ultralytics import YOLO

    if not FACE_MODEL_PATH.exists():
        raise FileNotFoundError(
            "未找到人脸检测权重文件 yolov8n-face.pt，请将其放到 face 目录后再运行。"
        )

    if not SEG_MODEL_PATH.exists():
        raise FileNotFoundError(
            "未找到分割权重文件 yolov8n-seg.pt，请将其放到 face 目录后再运行。"
        )

    face_model = YOLO(str(FACE_MODEL_PATH))
    seg_model = YOLO(str(SEG_MODEL_PATH))
    return face_model, seg_model


def clamp_box(box: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
    """将检测框裁剪到图像范围内。"""
    x1, y1, x2, y2 = box.astype(int).tolist()
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    return x1, y1, x2, y2


def draw_detections(frame: np.ndarray, result) -> None:
    """在画面上绘制人脸检测框。"""
    if result.boxes is None or len(result.boxes) == 0:
        return

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            frame,
            f"face {conf:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
        )


def extract_best_face_mask(
    frame: np.ndarray,
    face_box: np.ndarray,
    seg_result,
) -> Optional[np.ndarray]:
    """从分割结果中提取与人脸框最匹配的掩膜。"""
    if seg_result.masks is None or seg_result.boxes is None:
        return None

    seg_boxes = seg_result.boxes.xyxy.cpu().numpy()
    seg_classes = seg_result.boxes.cls.cpu().numpy().astype(int)
    masks = seg_result.masks.data.cpu().numpy()

    person_mask = None
    best_score = 0.0

    face_x1, face_y1, face_x2, face_y2 = face_box

    for seg_box, seg_cls, seg_mask in zip(seg_boxes, seg_classes, masks):
        # COCO 数据集中 0 表示 person
        if seg_cls != 0:
            continue

        sx1, sy1, sx2, sy2 = seg_box
        inter_x1 = max(face_x1, sx1)
        inter_y1 = max(face_y1, sy1)
        inter_x2 = min(face_x2, sx2)
        inter_y2 = min(face_y2, sy2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            continue

        score = inter_area / max(1.0, (face_x2 - face_x1) * (face_y2 - face_y1))
        if score > best_score:
            best_score = score
            person_mask = seg_mask

    if person_mask is None:
        return None

    resized_mask = cv2.resize(
        person_mask.astype(np.float32),
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    binary_mask = (resized_mask > 0.5).astype(np.uint8) * 255
    return binary_mask


def save_face_segment(
    frame: np.ndarray,
    face_box: np.ndarray,
    face_mask: np.ndarray,
    save_index: int,
) -> bool:
    """保存人脸区域的近似分割结果。"""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(face_box, width, height)
    if x2 <= x1 or y2 <= y1:
        return False

    face_crop = frame[y1:y2, x1:x2]
    mask_crop = face_mask[y1:y2, x1:x2]
    if face_crop.size == 0 or mask_crop.size == 0:
        return False

    segmented = cv2.bitwise_and(face_crop, face_crop, mask=mask_crop)
    alpha = np.where(mask_crop > 0, 255, 0).astype(np.uint8)
    rgba = cv2.cvtColor(segmented, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha

    output_path = OUTPUT_DIR / f"{save_index}.png"
    return cv2.imwrite(str(output_path), rgba)


def main() -> None:
    ensure_paths()
    face_model, seg_model = load_models()

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {VIDEO_PATH}")

    frame_index = 0
    save_index = 1

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_index += 1
            display_frame = frame.copy()

            face_results = face_model.predict(
                source=frame,
                conf=DETECT_CONF,
                verbose=False,
                device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
            )
            face_result = face_results[0]
            draw_detections(display_frame, face_result)

            if frame_index % SAVE_INTERVAL == 0 and face_result.boxes is not None and len(face_result.boxes) > 0:
                seg_results = seg_model.predict(
                    source=frame,
                    conf=SEG_CONF,
                    verbose=False,
                    classes=[0],
                    device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
                )
                seg_result = seg_results[0]
                face_boxes = face_result.boxes.xyxy.cpu().numpy()

                for face_box in face_boxes:
                    face_mask = extract_best_face_mask(frame, face_box, seg_result)
                    if face_mask is None:
                        continue

                    if save_face_segment(frame, face_box, face_mask, save_index):
                        print(f"已保存分割结果: {OUTPUT_DIR / f'{save_index}.png'}")
                        save_index += 1

            if SHOW_WINDOW:
                cv2.imshow(WINDOW_NAME, display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
