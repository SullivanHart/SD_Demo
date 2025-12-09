import ast
import cv2
import numpy as np
import pandas as pd

# ============ CONFIGURATION ============
NUM_CANDIDATES_TO_SHOW = 5  # Control how many candidate plates to display
SHOW_CROP_OVERLAY = True    # Show the license plate crop above car
SHOW_SCORES = True          # Show confidence scores
# ========================================

def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=10, line_length_x=200, line_length_y=200):
    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)
    cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)
    cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)
    cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)
    cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)
    return img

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

# Load CSV
try:
    results = pd.read_csv('./test_interpolated.csv')
    print(f"[INFO] Loaded {len(results)} rows from test_interpolated.csv")
except FileNotFoundError:
    print("[INFO] test_interpolated.csv not found, trying test.csv...")
    results = pd.read_csv('./test.csv')
    print(f"[INFO] Loaded {len(results)} rows from test.csv")

print(f"[INFO] Columns: {results.columns.tolist()}")

unique_cars = results['car_id'].unique()
print(f"[INFO] Found {len(unique_cars)} unique cars: {unique_cars}")

# Load video
video_path = 'sample.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"[ERROR] Could not open video: {video_path}")
    exit(1)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"[INFO] Video: {width}x{height} @ {fps:.2f} FPS, {total_frames} frames")

out = cv2.VideoWriter('./out_multi_candidates.mp4', fourcc, fps, (width, height))

# Extract best license plates and all candidates for each car
license_plate_data = {}

for car_id in unique_cars:
    car_data = results[results['car_id'] == car_id]
    if len(car_data) == 0:
        continue
    
    # Get the best detection
    max_score = car_data['license_number_score'].max()
    best_row = car_data[car_data['license_number_score'] == max_score].iloc[0]
    
    # Extract all unique candidates from the 'license_number_candidates' column
    all_candidates = []
    if 'license_number_candidates' in car_data.columns:
        for idx, row in car_data.iterrows():
            candidates_str = row.get('license_number_candidates', '')
            if isinstance(candidates_str, str) and candidates_str:
                candidates = candidates_str.split('|')
                all_candidates.extend(candidates)
    
    # If no candidates column, just use the license_number column
    if not all_candidates:
        all_candidates = car_data['license_number'].unique().tolist()
    
    # Count frequency of each candidate
    from collections import Counter
    candidate_counts = Counter(all_candidates)
    
    # Sort by frequency, then by length (prefer longer plates as tiebreaker)
    sorted_candidates = sorted(candidate_counts.items(), 
                              key=lambda x: (x[1], len(x[0])), 
                              reverse=True)
    
    # Get top N candidates
    top_candidates = [plate for plate, count in sorted_candidates[:NUM_CANDIDATES_TO_SHOW]]
    
    license_plate_data[car_id] = {
        'license_crop': None,
        'best_plate': best_row['license_number'],
        'candidates': top_candidates,
        'score': max_score
    }
    
    print(f"[INFO] Car {car_id}:")
    print(f"  Best plate: '{best_row['license_number']}' (score: {max_score:.3f})")
    print(f"  Top {len(top_candidates)} candidates: {top_candidates}")
    
    # Extract license crop from best frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(best_row['frame_nmr']))
    ret, frame = cap.read()
    
    if ret:
        try:
            bbox_str = str(best_row['license_plate_bbox']).replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
            x1, y1, x2, y2 = ast.literal_eval(bbox_str)
            
            license_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
            if license_crop.size > 0:
                # Resize crop for display
                crop_height = 80
                aspect_ratio = (x2 - x1) / max(1, (y2 - y1))
                crop_width = int(crop_height * aspect_ratio)
                license_crop = cv2.resize(license_crop, (crop_width, crop_height))
                license_plate_data[car_id]['license_crop'] = license_crop
        except Exception as e:
            print(f"[WARNING] Could not extract license crop for car {car_id}: {e}")

# Reset video to beginning
frame_nmr = -1
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Process frames
ret = True
frames_processed = 0
frames_with_detections = 0

print(f"\n[INFO] Processing video frames...")

while ret:
    ret, frame = cap.read()
    frame_nmr += 1
    
    if not ret:
        break
    
    frames_processed += 1
    
    # Get detections for this frame
    df_ = results[results['frame_nmr'] == frame_nmr]
    
    if len(df_) > 0:
        frames_with_detections += 1
    
    for row_indx in range(len(df_)):
        try:
            row = df_.iloc[row_indx]
            car_id = row['car_id']
            
            # Parse car bbox
            car_bbox_str = str(row['car_bbox']).replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
            car_x1, car_y1, car_x2, car_y2 = ast.literal_eval(car_bbox_str)
            
            # Parse license plate bbox
            lp_bbox_str = str(row['license_plate_bbox']).replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
            x1, y1, x2, y2 = ast.literal_eval(lp_bbox_str)
            
            # Draw car bounding box
            cv2.rectangle(frame, (int(car_x1), int(car_y1)), (int(car_x2), int(car_y2)), (0, 255, 0), 3)
            
            # Draw car ID
            car_label = f"Car {int(car_id)}"
            draw_text_with_background(frame, car_label, 
                                    (int(car_x1) + 5, int(car_y1) + 25),
                                    font_scale=0.7, thickness=2,
                                    text_color=(255, 255, 255), bg_color=(0, 255, 0))
            
            # Draw license plate box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            
            # Get candidate plates for this car
            if car_id in license_plate_data:
                candidates = license_plate_data[car_id]['candidates']
                best_plate = license_plate_data[car_id]['best_plate']
                
                # Determine position for candidate list (to the right of license plate)
                list_x = int(x2) + 10
                list_y = int(y1)
                
                # If too close to right edge, show below instead
                if list_x + 200 > width:
                    list_x = int(x1)
                    list_y = int(y2) + 10
                
                # Draw header
                current_y = list_y
                height_offset = draw_text_with_background(
                    frame, "Candidates:", (list_x, current_y + 20),
                    font_scale=0.5, thickness=1,
                    text_color=(255, 255, 255), bg_color=(50, 50, 50)
                )
                current_y += height_offset
                
                # Draw each candidate
                for i, candidate in enumerate(candidates):
                    # Highlight the best plate in green
                    if candidate == best_plate:
                        bg_color = (0, 200, 0)
                        text_color = (255, 255, 255)
                        prefix = "★ "
                    else:
                        bg_color = (200, 200, 200)
                        text_color = (0, 0, 0)
                        prefix = f"{i+1}. "
                    
                    text = f"{prefix}{candidate}"
                    
                    height_offset = draw_text_with_background(
                        frame, text, (list_x, current_y + 20),
                        font_scale=0.5, thickness=1,
                        text_color=text_color, bg_color=bg_color
                    )
                    current_y += height_offset
                
                # Optionally show crop overlay above car
                if SHOW_CROP_OVERLAY and license_plate_data[car_id]['license_crop'] is not None:
                    license_crop = license_plate_data[car_id]['license_crop']
                    H, W, _ = license_crop.shape
                    
                    overlay_y1 = int(car_y1) - H - 120
                    overlay_y2 = int(car_y1) - 120
                    overlay_x1 = int((car_x2 + car_x1 - W) / 2)
                    overlay_x2 = int((car_x2 + car_x1 + W) / 2)
                    
                    if overlay_y1 > 0 and overlay_x1 > 0 and overlay_x2 < width:
                        # Draw white border around crop
                        cv2.rectangle(frame, 
                                    (overlay_x1 - 2, overlay_y1 - 2),
                                    (overlay_x2 + 2, overlay_y2 + 2),
                                    (255, 255, 255), -1)
                        
                        # Place crop
                        frame[overlay_y1:overlay_y2, overlay_x1:overlay_x2, :] = license_crop
                        
                        # Draw best plate text above crop
                        text_y = overlay_y1 - 10
                        draw_text_with_background(
                            frame, f"{best_plate}", 
                            (overlay_x1, text_y),
                            font_scale=1.2, thickness=3,
                            text_color=(0, 0, 0), bg_color=(255, 255, 255)
                        )
                    
        except Exception as e:
            print(f"[WARNING] Error processing frame {frame_nmr}, row {row_indx}: {e}")
            continue
    
    # Write frame
    out.write(frame)
    
    # Progress update
    if frame_nmr % 30 == 0:
        progress = (frames_processed / total_frames) * 100
        print(f"[INFO] Progress: {progress:.1f}% ({frames_processed}/{total_frames} frames)")

print(f"\n[INFO] Processing complete!")
print(f"[INFO] Total frames: {frames_processed}")
print(f"[INFO] Frames with detections: {frames_with_detections}")
print(f"[INFO] Output saved to: out_multi_candidates.mp4")

out.release()
cap.release()
cv2.destroyAllWindows()