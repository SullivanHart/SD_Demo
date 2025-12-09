from ultralytics import YOLO
import cv2
from paddleocr import PaddleOCR
import torch
import os
from collections import defaultdict
import util
from sort.sort import *
from util import get_car, read_license_plate, write_csv

# GPU Configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[INFO] Using device: {device}")

if device == 'cuda':
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

results = {}
mot_tracker = Sort()

# Store multiple detections per car for smoothing
car_plate_history = defaultdict(list)  # car_id -> [(text, score), ...]
MAX_HISTORY = 10  # Keep last 10 detections per car

# load models
coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('license_plate_detector.pt')
ocr_reader = PaddleOCR(use_textline_orientation=True, lang='en')

# load video
cap = cv2.VideoCapture('./sample.mp4')

vehicles = [2, 3, 5, 7]

# read frames
frame_nmr = -1
ret = True
while ret:
    frame_nmr += 1
    print( f'{ '-'* 20 } Frame #: { frame_nmr } { '-'* 20 }' )
    ret, frame = cap.read()
    if ret:
        results[frame_nmr] = {}
        # detect vehicles
        detections = coco_model(frame)[0]
        detections_ = []
        for detection in detections.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = detection
            if int(class_id) in vehicles:
                detections_.append([x1, y1, x2, y2, score])

        # track vehicles
        track_ids = mot_tracker.update(np.asarray(detections_))

        # detect license plates
        license_plates = license_plate_detector(frame)[0]
        
        for idx, license_plate in enumerate(license_plates.boxes.data.tolist()):
            x1, y1, x2, y2, score, class_id = license_plate

            # assign license plate to car
            xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)

            if car_id != -1:
                # crop license plate
                license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]

                # Ensure the crop is valid and has proper dimensions
                if license_plate_crop.size == 0 or license_plate_crop.shape[0] < 10 or license_plate_crop.shape[1] < 10:
                    continue

                # Ensure the image is in BGR format (3 channels)
                if len(license_plate_crop.shape) == 2:  # Grayscale
                    license_plate_crop = cv2.cvtColor(license_plate_crop, cv2.COLOR_GRAY2BGR)
                elif license_plate_crop.shape[2] == 4:  # RGBA
                    license_plate_crop = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGRA2BGR)

                # Resize if too small
                h, w = license_plate_crop.shape[:2]
                if h < 32 or w < 100:
                    scale = max(32/h, 100/w, 2.0)
                    new_h, new_w = int(h * scale), int(w * scale)
                    license_plate_crop = cv2.resize(license_plate_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

                # Save crop
                crop_filename = f"license_plate_crops/frame{frame_nmr}_plate{idx}_car{car_id}.jpg"
                cv2.imwrite(crop_filename, license_plate_crop)

                # Enhance image for better OCR
                gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                enhanced = cv2.bilateralFilter(enhanced, 11, 17, 17)
                enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

                # Try OCR on enhanced version first
                license_plate_text, license_plate_text_score = read_license_plate(ocr_reader, enhanced_bgr)
                
                if license_plate_text is None:
                    license_plate_text, license_plate_text_score = read_license_plate(ocr_reader, license_plate_crop)

                # Store in history for smoothing
                if license_plate_text is not None:
                    # Remove hyphens and spaces for cleaner display
                    clean_text = license_plate_text.replace('-', '').replace(' ', '')
                    
                    car_plate_history[car_id].append((clean_text, license_plate_text_score))
                    
                    # Keep only recent history
                    if len(car_plate_history[car_id]) > MAX_HISTORY:
                        car_plate_history[car_id] = car_plate_history[car_id][-MAX_HISTORY:]
                    
                    # Get most common plate from history (voting system)
                    plate_votes = defaultdict(list)  # text -> [scores]
                    for text, sc in car_plate_history[car_id]:
                        plate_votes[text].append(sc)
                    
                    # Choose plate with highest average score
                    best_plate = None
                    best_avg_score = 0
                    for text, scores in plate_votes.items():
                        avg_score = sum(scores) / len(scores)
                        if avg_score > best_avg_score:
                            best_avg_score = avg_score
                            best_plate = text

                    sorted_candidates = sorted(
                        plate_votes.items(),
                        key=lambda kv: sum(kv[1]) / len(kv[1]),
                        reverse=True
                    )

                    top_candidates = [text for text, _ in sorted_candidates[:10]]
                    
                    # Store result with smoothed value
                    results[frame_nmr][car_id] = {
                        'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                        'license_plate': {
                            'bbox': [x1, y1, x2, y2],
                            'text': best_plate,
                            'bbox_score': score,
                            'text_score': best_avg_score,
                            'candidates': top_candidates # 'candidates': list(plate_votes.keys())[:3]  # Top 3 candidates
                        }
                    }
                    print(f"[SUCCESS] Car {car_id}: {best_plate} (score: {best_avg_score:.3f}, candidates: {list(plate_votes.keys())})")

# write results
print("\n=== FINAL RESULTS ===")
total_detections = sum(len(frame_data) for frame_data in results.values())
print(f"Total detections: {total_detections}")
for car_id, history in car_plate_history.items():
    print(f"Car {car_id}: {len(history)} readings")

write_csv(results, './test.csv')
print("\n[INFO] Results written to test.csv")