import string
import cv2
import numpy as np

# Map prohibited characters in US
ocr_corrections = {
    'O': '0',
}

# Maps when letters are expected (positions 0–2)
TO_LETTER = {
    '0': 'O',
    '1': 'I',
    '2': 'Z',
    '3':'B',
    '4':'A',
    '5': 'S',
    '6':'G',
    '7':'Z',
    '8': 'B',
    '9':'B'
}

# Maps when numbers are expected (positions 3+)
TO_NUMBER = {
    'A':'4',
    'B':'8',
    'C':'6',
    'D':'0',
    'E':'8',
    'F':'4',
    'G':'6',
    'H':'8',
    'I':'1',
    'J':'1',
    'K':'8',
    'L': '1',
    'M': '8',
    'N': '8',
    'O': '0',
    'P': '9',
    'Q': '0',
    'R': 'D',
    'S': '5',
    'T': '1',
    'U': '4',
    'V': '4',
    'W': '8',
    'X': '8',
    'Y': '4',
    'Z': '2',
}

import string

def remove_non_alphanumeric(text):
    """Remove anything that is NOT a letter or number."""
    allowed = set(string.ascii_uppercase + string.digits)
    return "".join([c for c in text if c in allowed])


def enforce_plate_pattern(text):
    """
    Force pattern:
        ABC123 or ABC1234
    """

    if len(text) < 6 or len(text) > 8:
        return text  # too short to force pattern

    chars = list(text)

    # First 3 mapped to letters
    for i in range(3):
        c = chars[i]
        if c.isdigit():
            chars[i] = TO_LETTER.get(c, c)

    # Remaining mapped to digits
    for i in range(3, len(chars)):
        c = chars[i]
        if c.isalpha():
            chars[i] = TO_NUMBER.get(c, c)

    return "".join(chars)

def format_license(text):
    """Remove hyphens/spaces, apply OCR corrections, enforce pattern."""

    # Normalize
    text = text.upper().replace(" ", "").replace("-", "").replace(".", "")

    # Remove ANY non-alphanumeric character
    text = remove_non_alphanumeric(text)

    # Apply correction table (your existing ocr_corrections)
    formatted = ""
    for c in text:
        formatted += ocr_corrections.get(c, c)

    formatted = formatted[:8]

    # Optional: enforce ABC123 pattern if you're using that
    formatted = enforce_plate_pattern(formatted)

    return formatted

# def write_csv(results, output_path):
#     with open(output_path, 'w') as f:
#         f.write('{},{},{},{},{},{},{}\n'.format(
#             'frame_nmr', 'car_id', 'car_bbox',
#             'license_plate_bbox', 'license_plate_bbox_score',
#             'license_number', 'license_number_score'
#         ))
#         for frame_nmr in results.keys():
#             for car_id in results[frame_nmr].keys():
#                 if 'car' in results[frame_nmr][car_id] and \
#                    'license_plate' in results[frame_nmr][car_id] and \
#                    'text' in results[frame_nmr][car_id]['license_plate']:
#                     f.write('{},{},{},{},{},{},{}\n'.format(
#                         frame_nmr,
#                         car_id,
#                         '[{} {} {} {}]'.format(*results[frame_nmr][car_id]['car']['bbox']),
#                         '[{} {} {} {}]'.format(*results[frame_nmr][car_id]['license_plate']['bbox']),
#                         results[frame_nmr][car_id]['license_plate']['bbox_score'],
#                         results[frame_nmr][car_id]['license_plate']['text'],
#                         results[frame_nmr][car_id]['license_plate']['text_score']
#                     ))

def write_csv(results, output_path):
    with open(output_path, 'w') as f:
        f.write('{},{},{},{},{},{},{},{}\n'.format(
            'frame_nmr','car_id','car_bbox',
            'license_plate_bbox','license_plate_bbox_score',
            'license_number','license_number_score',
            'license_number_candidates'
        ))
        for frame_nmr in results.keys():
            for car_id in results[frame_nmr].keys():
                if 'car' in results[frame_nmr][car_id] and \
                   'license_plate' in results[frame_nmr][car_id] and \
                   'text' in results[frame_nmr][car_id]['license_plate']:
                    candidates = results[frame_nmr][car_id]['license_plate'].get('candidates', [])
                    candidate_str = "|".join(candidates)  

                    f.write('{},{},{},{},{},{},{},{}\n'.format(
                        frame_nmr,
                        car_id,
                        '[{} {} {} {}]'.format(*results[frame_nmr][car_id]['car']['bbox']),
                        '[{} {} {} {}]'.format(*results[frame_nmr][car_id]['license_plate']['bbox']),
                        results[frame_nmr][car_id]['license_plate']['bbox_score'],
                        results[frame_nmr][car_id]['license_plate']['text'], 
                        results[frame_nmr][car_id]['license_plate']['text_score'],
                        candidate_str
                    ))


def license_complies_format(text):
    """Accept 2-8 characters, uppercase letters and digits"""
    clean_text = text.replace(' ', '').replace('-', '').upper()
    if len(clean_text) < 2 or len(clean_text) > 8:
        return False
    allowed_chars = set(string.ascii_uppercase + '0123456789')
    for c in clean_text:
        if c not in allowed_chars:
            return False
    return True

def read_license_plate(ocr_reader, license_plate_crop):
    try:
        # Validate image shape
        if len(license_plate_crop.shape) != 3 or license_plate_crop.shape[2] != 3:
            return None, 0.0
        
        # Run OCR
        ocr_result = ocr_reader.ocr(license_plate_crop)
        
        # Handle None or empty results
        if not ocr_result or len(ocr_result) == 0:
            return None, 0.0
        
        # Extract text and confidence from result
        all_text = []
        all_scores = []
        
        for result_dict in ocr_result:
            if isinstance(result_dict, dict):
                if 'rec_texts' in result_dict and 'rec_scores' in result_dict:
                    texts = result_dict['rec_texts']
                    scores = result_dict['rec_scores']
                    
                    for text, score in zip(texts, scores):
                        all_text.append(str(text))
                        all_scores.append(float(score))
        
        if not all_text:
            return None, 0.0
        
        # Combine all detected text
        license_plate_text = "".join(all_text).strip()
        license_plate_text_score = sum(all_scores) / len(all_scores)
        
        # Format and validate (removes hyphens automatically)
        formatted_text = format_license(license_plate_text)
        
        if license_complies_format(formatted_text):
            return formatted_text, license_plate_text_score
        else:
            # Return it anyway if we got something reasonable
            if len(formatted_text) >= 2:
                return formatted_text, license_plate_text_score
            return None, 0.0
            
    except Exception as e:
        return None, 0.0

def get_car(license_plate, vehicle_track_ids):
    """Find the car bbox and ID that contains the license plate bbox"""
    x1, y1, x2, y2, score, class_id = license_plate
    
    # Calculate center point of license plate
    lp_center_x = (x1 + x2) / 2
    lp_center_y = (y1 + y2) / 2
    
    best_car_id = -1
    best_iou = 0
    best_car_bbox = (-1, -1, -1, -1)
    
    for j, (xcar1, ycar1, xcar2, ycar2, car_id) in enumerate(vehicle_track_ids):
        # Check if license plate center is inside car bbox
        if xcar1 <= lp_center_x <= xcar2 and ycar1 <= lp_center_y <= ycar2:
            # Calculate overlap
            x_left = max(x1, xcar1)
            y_top = max(y1, ycar1)
            x_right = min(x2, xcar2)
            y_bottom = min(y2, ycar2)
            
            if x_right > x_left and y_bottom > y_top:
                intersection_area = (x_right - x_left) * (y_bottom - y_top)
                license_plate_area = (x2 - x1) * (y2 - y1)
                
                overlap_ratio = intersection_area / license_plate_area if license_plate_area > 0 else 0
                
                if overlap_ratio > best_iou:
                    best_iou = overlap_ratio
                    best_car_id = int(car_id)
                    best_car_bbox = (xcar1, ycar1, xcar2, ycar2)
    
    if best_car_id != -1:
        return best_car_bbox[0], best_car_bbox[1], best_car_bbox[2], best_car_bbox[3], best_car_id
    
    return -1, -1, -1, -1, -1