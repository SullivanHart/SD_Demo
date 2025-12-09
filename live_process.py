import cv2
import numpy as np
from ultralytics import YOLO
from sort.sort import Sort
from util import read_license_plate
from paddleocr import PaddleOCR

# ============ CONFIGURATION ============
CAMERA_INDEX = 0  # Change to 1, 2, etc. if you have multiple cameras
DISPLAY_WIDTH = 1280  # Display resolution
DISPLAY_HEIGHT = 720
MIN_LP_CONFIDENCE = 0.3  # Minimum confidence for license plate detection
MIN_VEHICLE_CONFIDENCE = 0.4  # Minimum confidence for vehicle detection
# ========================================

# Vehicle classes from COCO dataset
vehicles = [2, 3, 5, 7]  # car, motorcycle, bus, truck

def draw_text_with_background(frame, text, position, font_scale=0.6, thickness=2, 
                              text_color=(0, 0, 0), bg_color=(255, 255, 255), 
                              padding=5):
    """Draw text with a background rectangle for better visibility"""
    x, y = position
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 
                                                   font_scale, thickness)
    
    # Draw background
    cv2.rectangle(frame, 
                 (x - padding, y - text_h - padding),
                 (x + text_w + padding, y + baseline + padding),
                 bg_color, -1)
    
    # Draw text
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 
               font_scale, text_color, thickness)
    
    return text_h + baseline + 2 * padding

def process_livestream():
    """Main function to process livestream from USB camera"""
    
    print("[INFO] Loading models...")
    
    # Load models
    coco_model = YOLO('yolov8n.pt')
    license_plate_detector = YOLO('license_plate_detector.pt')
    
    # Initialize PaddleOCR
    ocr_reader = PaddleOCR(use_textline_orientation=True, lang='en')
    
    # Initialize SORT tracker
    mot_tracker = Sort()
    
    print("[INFO] Models loaded successfully")
    
    # Initialize camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {CAMERA_INDEX}")
        print("[INFO] Make sure your USB camera is connected")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"[INFO] Camera opened: {actual_width}x{actual_height} @ {fps:.1f} FPS")
    print(f"[INFO] Display resolution: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
    print("[INFO] Press 'q' to quit, 's' to save screenshot")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("[ERROR] Failed to grab frame")
            break
        
        frame_count += 1
        display_frame = frame.copy()
        
        # Detect vehicles
        detections = coco_model(frame)[0]
        vehicle_detections = []
        
        for detection in detections.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = detection
            if int(class_id) in vehicles and score >= MIN_VEHICLE_CONFIDENCE:
                vehicle_detections.append([x1, y1, x2, y2, score])
        
        # Track vehicles
        if len(vehicle_detections) > 0:
            track_ids = mot_tracker.update(np.asarray(vehicle_detections))
        else:
            track_ids = np.empty((0, 5))
        
        # Detect license plates
        license_plates = license_plate_detector(frame)[0]
        
        # Draw all tracked vehicles (even without license plates)
        for track in track_ids:
            xcar1, ycar1, xcar2, ycar2, car_id = track
            car_bbox = (int(xcar1), int(ycar1), int(xcar2), int(ycar2))
            
            # Draw car bounding box
            cv2.rectangle(display_frame, 
                         (car_bbox[0], car_bbox[1]), 
                         (car_bbox[2], car_bbox[3]), 
                         (0, 255, 0), 3)
            
            # Draw car ID
            car_label = f"Car {int(car_id)}"
            draw_text_with_background(display_frame, car_label, 
                                    (car_bbox[0] + 5, car_bbox[1] + 25),
                                    font_scale=0.7, thickness=2,
                                    text_color=(255, 255, 255), bg_color=(0, 255, 0))
        
        # Process license plates
        for license_plate in license_plates.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = license_plate
            
            if score < MIN_LP_CONFIDENCE:
                continue
            
            # Find which vehicle this plate belongs to
            lp_center_x = (x1 + x2) / 2
            lp_center_y = (y1 + y2) / 2
            
            assigned_car_id = -1
            assigned_car_bbox = None
            
            for track in track_ids:
                xcar1, ycar1, xcar2, ycar2, car_id = track
                
                # Check if license plate center is inside car bbox
                if xcar1 <= lp_center_x <= xcar2 and ycar1 <= lp_center_y <= ycar2:
                    assigned_car_id = int(car_id)
                    assigned_car_bbox = (int(xcar1), int(ycar1), int(xcar2), int(ycar2))
                    break
            
            if assigned_car_id == -1:
                continue
            
            # Crop license plate
            license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
            
            if license_plate_crop.size == 0:
                continue
            
            # Read license plate text
            license_plate_text, license_plate_text_score = read_license_plate(
                ocr_reader, license_plate_crop
            )
            
            if license_plate_text is None:
                continue
            
            # Draw license plate box
            cv2.rectangle(display_frame, 
                         (int(x1), int(y1)), 
                         (int(x2), int(y2)), 
                         (0, 0, 255), 2)
            
            # Show license plate crop above car
            H, W = license_plate_crop.shape[:2]
            
            # Resize crop for display
            crop_height = 80
            aspect_ratio = W / max(1, H)
            crop_width = int(crop_height * aspect_ratio)
            display_crop = cv2.resize(license_plate_crop, (crop_width, crop_height))
            
            overlay_y1 = assigned_car_bbox[1] - crop_height - 60
            overlay_y2 = assigned_car_bbox[1] - 60
            overlay_x1 = int((assigned_car_bbox[2] + assigned_car_bbox[0] - crop_width) / 2)
            overlay_x2 = overlay_x1 + crop_width
            
            if overlay_y1 > 0 and overlay_x1 > 0 and overlay_x2 < actual_width:
                # Draw white border around crop
                cv2.rectangle(display_frame, 
                            (overlay_x1 - 2, overlay_y1 - 2),
                            (overlay_x2 + 2, overlay_y2 + 2),
                            (255, 255, 255), -1)
                
                # Place crop
                display_frame[overlay_y1:overlay_y2, overlay_x1:overlay_x2] = display_crop
                
                # Draw license plate text above crop
                text_y = overlay_y1 - 10
                draw_text_with_background(
                    display_frame, license_plate_text, 
                    (overlay_x1, text_y),
                    font_scale=1.0, thickness=2,
                    text_color=(0, 0, 0), bg_color=(255, 255, 255)
                )
                
                # Draw confidence below license plate
                conf_text = f"{license_plate_text_score:.2f}"
                draw_text_with_background(
                    display_frame, conf_text,
                    (int(x1), int(y2) + 25),
                    font_scale=0.5, thickness=1,
                    text_color=(255, 255, 255), bg_color=(0, 0, 255)
                )
        
        # Add FPS counter
        fps_text = f"FPS: {fps:.1f}"
        draw_text_with_background(display_frame, fps_text,
                                (10, 30),
                                font_scale=0.6, thickness=2,
                                text_color=(255, 255, 255), bg_color=(0, 0, 0))
        
        # Resize for display if needed
        if actual_width != DISPLAY_WIDTH or actual_height != DISPLAY_HEIGHT:
            display_frame = cv2.resize(display_frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        
        # Show frame
        cv2.imshow('License Plate Detection - Livestream', display_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Quitting...")
            break
        elif key == ord('s'):
            filename = f'screenshot_{frame_count}.jpg'
            cv2.imwrite(filename, display_frame)
            print(f"[INFO] Screenshot saved: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released")

if __name__ == "__main__":
    process_livestream()