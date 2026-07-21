import os
import cv2
from ultralytics import YOLO
import numpy as np
import time
from .config import Config
from .compliance import associate_ppe_to_persons, TemporalWorker

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
BEST_MODEL_PATH = Config.MODEL_PATH

model = None
model_classes = []

# Set of PPE-related class names to extract from model output
PPE_CLASSES = {'Hardhat', 'Safety Vest', 'Mask', 'NO-Hardhat', 'NO-Safety Vest', 'NO-Mask'}


def load_model():
    global model, model_classes
    if model is None:
        if os.path.exists(BEST_MODEL_PATH):
            model = YOLO(BEST_MODEL_PATH)
            print(f"[Detector] Loaded model: {BEST_MODEL_PATH}")
        else:
            print(f"[Detector] WARNING: {BEST_MODEL_PATH} not found. Falling back to {Config.FALLBACK_MODEL_PATH}")
            model = YOLO(Config.FALLBACK_MODEL_PATH)
        model_classes = list(model.names.values()) if hasattr(model, 'names') else []
        print(f"[Detector] Model classes: {model_classes}")


def get_model_info():
    load_model()
    return {
        "model_path": BEST_MODEL_PATH if os.path.exists(BEST_MODEL_PATH) else Config.FALLBACK_MODEL_PATH,
        "is_fallback": not os.path.exists(BEST_MODEL_PATH),
        "classes": model_classes,
        "required_ppe": list(Config.REQUIRED_PPE.keys()),
        "unsupported_ppe": ["Safety Glasses"],
    }


def _parse_detections(results, names):
    """
    Parse YOLO result boxes into persons and PPE items.
    Uses EXACT case-sensitive class name matching from model.names.
    FIX: Threshold lookup uses exact class name (no .lower() conversion).
    """
    persons = []
    ppe_items = []

    if results.boxes is None:
        return persons, ppe_items

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].cpu().numpy().tolist()
        cls_name = names[cls_id]  # Exact case from model — e.g. 'Person', 'Hardhat'

        # CRITICAL FIX: lookup threshold with EXACT class name, not lowercased
        thresh = Config.CONFIDENCE_THRESHOLDS.get(cls_name, Config.DEFAULT_CONFIDENCE)

        if conf < thresh:
            continue

        if cls_name == 'Person':
            persons.append({'box': xyxy, 'conf': conf})
        elif cls_name in PPE_CLASSES:
            ppe_items.append({'box': xyxy, 'class_name': cls_name, 'conf': conf})

    return persons, ppe_items


def _parse_detections_with_track(results, names):
    """Same as _parse_detections but also extracts tracking IDs for video frames."""
    persons = []
    ppe_items = []

    if results.boxes is None:
        return persons, ppe_items

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].cpu().numpy().tolist()
        cls_name = names[cls_id]
        track_id = int(box.id[0]) if box.id is not None else None

        thresh = Config.CONFIDENCE_THRESHOLDS.get(cls_name, Config.DEFAULT_CONFIDENCE)
        if conf < thresh:
            continue

        if cls_name == 'Person':
            persons.append({'box': xyxy, 'conf': conf, 'track_id': track_id})
        elif cls_name in PPE_CLASSES:
            ppe_items.append({'box': xyxy, 'class_name': cls_name, 'conf': conf})

    return persons, ppe_items


def process_image(image_path, output_path=None):
    """
    Runs YOLO inference on a still image and returns persons, ppe_items, and metadata.
    Uses TTA and high inference resolution for maximum accuracy.
    """
    load_model()
    start_time = time.time()

    # Run inference with TTA and configured resolution
    results = model(
        image_path,
        imgsz=Config.INFERENCE_SIZE,
        augment=Config.USE_TTA,
        iou=Config.NMS_IOU_THRESHOLD,
        agnostic_nms=Config.NMS_AGNOSTIC,
        verbose=False,
    )[0]

    inference_time_ms = int((time.time() - start_time) * 1000)
    names = model.names

    persons, ppe_items = _parse_detections(results, names)

    height, width = results.orig_shape
    metadata = {
        "image_width": width,
        "image_height": height,
        "inference_time_ms": inference_time_ms,
        "model_name": get_model_info()['model_path'],
        "model_classes": model_classes,
        "total_ppe_detections": len(ppe_items),
    }

    return persons, ppe_items, metadata


def process_video(video_path, output_path):
    """
    Processes a video with YOLO tracking + temporal consistency smoothing.
    Returns final per-worker compliance summaries and metadata.
    """
    load_model()
    start_time = time.time()

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    tracked_workers = {}  # track_id -> TemporalWorker
    total_ppe_detected = 0
    frame_idx = 0

    for results in model.track(
        video_path,
        stream=True,
        persist=True,
        imgsz=Config.VIDEO_INFERENCE_SIZE,
        device=Config.VIDEO_DEVICE,
        conf=Config.VIDEO_TRACKING_CONFIDENCE,
        iou=Config.VIDEO_TRACKING_IOU,
        vid_stride=Config.VIDEO_FRAME_STRIDE,
        verbose=False,
    ):
        frame_idx += Config.VIDEO_FRAME_STRIDE

        if results.orig_img is None:
            break

        frame_img = results.orig_img.copy()
        names = model.names

        persons, ppe_items = _parse_detections_with_track(results, names)
        total_ppe_detected += len(ppe_items)

        # Associate PPE to persons in this frame
        compliance_results, unassigned_ppe = associate_ppe_to_persons(persons, ppe_items)

        frame_results = []
        for i, person_res in enumerate(compliance_results):
            orig_person = persons[i]
            t_id = orig_person.get('track_id')
            if t_id is None:
                t_id = f"untracked_{frame_idx}_{i}"

            if t_id not in tracked_workers:
                tracked_workers[t_id] = TemporalWorker(t_id)

            worker_obj = tracked_workers[t_id]
            worker_obj.add_observation(person_res)

            # Get temporally smoothed state
            smoothed = worker_obj.get_aggregated_status()

            # Always use current-frame bounding box for drawing
            smoothed['box'] = person_res['box']
            smoothed['assigned_ppe'] = person_res['assigned_ppe']
            smoothed['ambiguous_ppe'] = person_res['ambiguous_ppe']
            smoothed['worker_id'] = t_id

            frame_results.append(smoothed)

        draw_compliance_boxes_on_image(frame_img, frame_results, unassigned_ppe)
        out.write(frame_img)

    out.release()

    processing_time_ms = int((time.time() - start_time) * 1000)
    avg_fps = frame_idx / (processing_time_ms / 1000) if processing_time_ms > 0 else 0

    # Build final summaries from temporal aggregation
    final_worker_summaries = []
    for t_id, w_obj in tracked_workers.items():
        if w_obj.history:
            status = w_obj.get_aggregated_status()
            if status is not None:
                final_worker_summaries.append(status)

    metadata = {
        "model_name": get_model_info()['model_path'],
        "total_frames": total_frames,
        "processed_frames": frame_idx,
        "skipped_frames": total_frames - frame_idx,
        "video_processing_time_ms": processing_time_ms,
        "avg_fps": round(avg_fps, 1),
        "tracked_workers": len(tracked_workers),
        "total_ppe_detections": total_ppe_detected,
    }

    return final_worker_summaries, metadata


def draw_compliance_boxes_on_image(img, compliance_results, unassigned_ppe=None, draw_associations=False):
    """
    Draws compliance annotations onto an image array in-place.
    Green = compliant, Red = non-compliant, Orange = ambiguous/review.
    """
    for person in compliance_results:
        box = person['box']
        x1, y1, x2, y2 = map(int, box)
        worker_id = person.get('worker_id', '?')
        score = person.get('safety_score', 0)
        risk = person.get('risk_level', 'CRITICAL')

        if person.get('is_compliant'):
            color = (0, 200, 0)      # Green
        elif person.get('ambiguous'):
            color = (0, 165, 255)    # Orange — ambiguous/manual review
        else:
            color = (0, 0, 220)      # Red — non-compliant

        # Person bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label background + text
        label = f"W{worker_id} | {score}/100 | {risk}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_y = max(y1 - 25, th + 5)
        cv2.rectangle(img, (x1, label_y - th - 4), (x1 + tw + 4, label_y + 2), color, -1)
        text_color = (255, 255, 255) if color != (0, 200, 0) else (0, 0, 0)
        cv2.putText(img, label, (x1 + 2, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)

        # Missing PPE annotation below box
        missing = person.get('missing', [])
        if missing:
            miss_str = "Missing: " + ", ".join(missing)
            cv2.putText(img, miss_str, (x1, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1, cv2.LINE_AA)

        # PPE item boxes
        for ppe in person.get('assigned_ppe', []):
            px1, py1, px2, py2 = map(int, ppe['box'])
            cls = ppe['class_name']
            ppe_color = (60, 200, 60) if not cls.startswith('NO-') else (0, 60, 200)
            cv2.rectangle(img, (px1, py1), (px2, py2), ppe_color, 1)
            cv2.putText(img, cls, (px1, max(py1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ppe_color, 1, cv2.LINE_AA)

            if draw_associations:
                pcx = (px1 + px2) // 2
                pcy = (py1 + py2) // 2
                wcx = (x1 + x2) // 2
                wcy = y1 + int((y2 - y1) * 0.15)
                cv2.line(img, (wcx, wcy), (pcx, pcy), (200, 200, 0), 1)

        # Ambiguous PPE boxes
        for ppe in person.get('ambiguous_ppe', []):
            px1, py1, px2, py2 = map(int, ppe['box'])
            cv2.rectangle(img, (px1, py1), (px2, py2), (0, 165, 255), 2)

    # Unassigned PPE (gray)
    if unassigned_ppe:
        for ppe in unassigned_ppe:
            px1, py1, px2, py2 = map(int, ppe['box'])
            cv2.rectangle(img, (px1, py1), (px2, py2), (140, 140, 140), 1)

    return img


def draw_compliance_boxes(image_path, output_path, compliance_results, unassigned_ppe=None, draw_associations=False):
    """Load image from disk, draw compliance annotations, and save."""
    img = cv2.imread(image_path)
    if img is None:
        return False
    img = draw_compliance_boxes_on_image(img, compliance_results, unassigned_ppe, draw_associations)
    cv2.imwrite(output_path, img)
    return True


def generate_live_frames(rtsp_url=None):
    """
    Generator yielding MJPEG frames for live streaming.
    Uses YOLO tracking + PPE association per frame.
    """
    load_model()
    source = rtsp_url if rtsp_url else '0'

    try:
        for results in model.track(
            source,
            stream=True,
            persist=True,
            imgsz=Config.VIDEO_INFERENCE_SIZE,
            device=Config.VIDEO_DEVICE,
            conf=Config.VIDEO_TRACKING_CONFIDENCE,
            iou=Config.VIDEO_TRACKING_IOU,
            verbose=False,
        ):
            if results.orig_img is None:
                continue

            frame_img = results.orig_img.copy()
            names = model.names
            persons, ppe_items = _parse_detections_with_track(results, names)

            compliance_results, unassigned_ppe = associate_ppe_to_persons(persons, ppe_items)
            draw_compliance_boxes_on_image(frame_img, compliance_results, unassigned_ppe, draw_associations=False)

            ret, buffer = cv2.imencode('.jpg', frame_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                continue

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    except Exception as e:
        print(f"[Live stream] Error: {e}")
