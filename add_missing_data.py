import csv
import numpy as np
from scipy.interpolate import interp1d
from collections import Counter


def get_best_license_plate(data, car_id):
    """Select plate by frequency first, score second."""
    car_data = [
        row for row in data
        if int(float(row['car_id'])) == int(float(car_id))
        and row['license_number'] not in ('0', '', None)
    ]
    
    if not car_data:
        return '0', 0.0

    # Collect all plates and scores
    plate_scores = {}
    for row in car_data:
        try:
            plate = row['license_number']
            score = float(row['license_number_score'])
            plate_scores.setdefault(plate, []).append(score)
        except:
            pass

    # Frequency dictionary
    freq = {plate: len(scores) for plate, scores in plate_scores.items()}

    # Step 1: highest frequency
    max_freq = max(freq.values())
    freq_candidates = [
        plate for plate, count in freq.items()
        if count == max_freq
    ]

    # Step 2: among ties, highest average score
    best_plate = None
    best_avg = -1.0
    for plate in freq_candidates:
        avg_score = np.mean(plate_scores[plate])
        if avg_score > best_avg:
            best_avg = avg_score
            best_plate = plate

    # Return best plate and its average score
    return best_plate, best_avg


def interpolate_bounding_boxes(data):
    # Extract necessary data columns from input data
    frame_numbers = np.array([int(row['frame_nmr']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])
    car_bboxes = np.array([list(map(float, row['car_bbox'][1:-1].split())) for row in data])
    license_plate_bboxes = np.array([list(map(float, row['license_plate_bbox'][1:-1].split())) for row in data])

    interpolated_data = []
    unique_car_ids = np.unique(car_ids)
    
    print(f"\n[INFO] Processing {len(unique_car_ids)} unique cars")
    
    for car_id in unique_car_ids:
        print(f"\n[INFO] Processing car {car_id}")
        
        # Get best license plate for this car
        best_plate, best_score = get_best_license_plate(data, car_id)
        
        frame_numbers_ = [p['frame_nmr'] for p in data if int(float(p['car_id'])) == int(float(car_id))]

        # Filter data for a specific car ID
        car_mask = car_ids == car_id
        car_frame_numbers = frame_numbers[car_mask]
        car_bboxes_interpolated = []
        license_plate_bboxes_interpolated = []

        first_frame_number = car_frame_numbers[0]
        last_frame_number = car_frame_numbers[-1]
        
        print(f"  Frame range: {first_frame_number} to {last_frame_number} ({last_frame_number - first_frame_number + 1} frames)")

        for i in range(len(car_bboxes[car_mask])):
            frame_number = car_frame_numbers[i]
            car_bbox = car_bboxes[car_mask][i]
            license_plate_bbox = license_plate_bboxes[car_mask][i]

            if i > 0:
                prev_frame_number = car_frame_numbers[i-1]
                prev_car_bbox = car_bboxes_interpolated[-1]
                prev_license_plate_bbox = license_plate_bboxes_interpolated[-1]

                if frame_number - prev_frame_number > 1:
                    # Interpolate missing frames' bounding boxes
                    frames_gap = frame_number - prev_frame_number
                    x = np.array([prev_frame_number, frame_number])
                    x_new = np.linspace(prev_frame_number, frame_number, num=frames_gap, endpoint=False)
                    interp_func = interp1d(x, np.vstack((prev_car_bbox, car_bbox)), axis=0, kind='linear')
                    interpolated_car_bboxes = interp_func(x_new)
                    interp_func = interp1d(x, np.vstack((prev_license_plate_bbox, license_plate_bbox)), axis=0, kind='linear')
                    interpolated_license_plate_bboxes = interp_func(x_new)

                    car_bboxes_interpolated.extend(interpolated_car_bboxes[1:])
                    license_plate_bboxes_interpolated.extend(interpolated_license_plate_bboxes[1:])

            car_bboxes_interpolated.append(car_bbox)
            license_plate_bboxes_interpolated.append(license_plate_bbox)

        # Create rows for all interpolated frames
        for i in range(len(car_bboxes_interpolated)):
            frame_number = first_frame_number + i
            row = {}
            row['frame_nmr'] = str(frame_number)
            row['car_id'] = str(car_id)
            row['car_bbox'] = ' '.join(map(str, car_bboxes_interpolated[i]))
            row['license_plate_bbox'] = ' '.join(map(str, license_plate_bboxes_interpolated[i]))

            if str(frame_number) not in frame_numbers_:
                # Imputed row - use best plate from this car
                row['license_plate_bbox_score'] = '0'
                row['license_number'] = best_plate  # Use best plate instead of '0'
                row['license_number_score'] = str(best_score)
            else:
                # Original row - use best plate for consistency
                original_row = [p for p in data if int(p['frame_nmr']) == frame_number and int(float(p['car_id'])) == int(float(car_id))][0]
                row['license_plate_bbox_score'] = original_row['license_plate_bbox_score'] if 'license_plate_bbox_score' in original_row else '0'
                row['license_number'] = best_plate  # Use best plate for consistency
                row['license_number_score'] = str(best_score)

            interpolated_data.append(row)
        
        print(f"  Generated {len(car_bboxes_interpolated)} total frames")

    return interpolated_data


print("[INFO] Loading test.csv...")

# Load the CSV file
try:
    with open('test.csv', 'r') as file:
        reader = csv.DictReader(file)
        data = list(reader)
    
    print(f"[INFO] Loaded {len(data)} rows from test.csv")
    
    if len(data) == 0:
        print("[ERROR] test.csv is empty! Run main.py first to generate detections.")
        exit(1)
    
except FileNotFoundError:
    print("[ERROR] test.csv not found! Run main.py first.")
    exit(1)

# Interpolate missing data
print("\n[INFO] Starting interpolation...")
interpolated_data = interpolate_bounding_boxes(data)

print(f"\n[INFO] Interpolation complete! Generated {len(interpolated_data)} total rows")

# Write updated data to a new CSV file
header = ['frame_nmr', 'car_id', 'car_bbox', 'license_plate_bbox', 'license_plate_bbox_score', 'license_number', 'license_number_score']
with open('test_interpolated.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=header)
    writer.writeheader()
    writer.writerows(interpolated_data)

print(f"[INFO] Results written to test_interpolated.csv")

# Show summary
unique_cars = set(row['car_id'] for row in interpolated_data)
print(f"\n[SUMMARY]")
print(f"  Total cars: {len(unique_cars)}")
print(f"  Total frames: {len(interpolated_data)}")
for car_id in sorted(unique_cars, key=int):
    car_rows = [r for r in interpolated_data if r['car_id'] == car_id]
    plate = car_rows[0]['license_number']
    print(f"  Car {car_id}: {len(car_rows)} frames, plate = '{plate}'")