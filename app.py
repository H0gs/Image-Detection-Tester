from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import os
import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# ============================================
# CONFIGURATION & SETTINGS
# ============================================

app = Flask(__name__)
with open("api_key.txt", "r") as f:
    api_key = f.read().strip()
app.secret_key = api_key

# Model Settings
MODEL_PATH = 'yolo/best.pt'  # Path to your trained model
CONFIDENCE_THRESHOLD = 0.25  # Minimum confidence for detections

# Directory Settings
TRASH_IMAGES_DIR = 'test_images/with_trash'      # Folder with images containing trash
NO_TRASH_IMAGES_DIR = 'test_images/without_trash' # Folder with images without trash
OUTPUT_DIR = 'test_results'                       # Directory for annotated results
RESULTS_JSON = 'test_results/results.json'        # JSON file to store results

# Image Settings
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif', 'webp'}

# Detection Settings
BOX_COLOR_CORRECT = (0, 255, 0)      # Green for correct detections
BOX_COLOR_INCORRECT = (0, 0, 255)    # Red for incorrect detections
BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Trash-related classes to detect
TRASH_CLASSES = [
    'bottle', 'cup', 'bowl', 'wine glass',
    'fork', 'knife', 'spoon',
    'backpack', 'umbrella', 'handbag', 'suitcase',
    'book', 'cell phone', 'laptop', 'keyboard', 'mouse',
    'chair', 'couch', 'bed', 'dining table',
    'refrigerator', 'microwave', 'oven', 'toaster',
    'sink', 'toilet', 'tv', 'vase', 'scissors',
    'teddy bear', 'clock', 'potted plant', 'trash', 'garbage_bag',
    'Plastic bag + wrapper', 'Aluminium foil', 'Bottle cap',
    'Broken glass', 'Can', 'Carton', 'Cigarette', 'Plastic container',
    'Paper', 'Cardboard', 'Metal', 'Glass', 'Plastic', 'Waste'
]

# ============================================
# UTILITY FUNCTIONS
# ============================================

def create_directories():
    """Create necessary directories if they don't exist"""
    os.makedirs(TRASH_IMAGES_DIR, exist_ok=True)
    os.makedirs(NO_TRASH_IMAGES_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_image_files(directory):
    """Get all image files from a directory"""
    if not os.path.exists(directory):
        return []
    
    image_files = []
    for file in os.listdir(directory):
        if file.lower().split('.')[-1] in ALLOWED_IMAGE_EXTENSIONS:
            image_files.append(os.path.join(directory, file))
    
    return sorted(image_files)

# ============================================
# TRASH DETECTION FUNCTIONS
# ============================================

def detect_trash_in_image(image_path, model):
    """
    Detect trash in a single image
    
    Returns:
        tuple: (has_trash, confidence, types, count, detections)
    """
    img = cv2.imread(image_path)
    if img is None:
        return False, 0, [], 0, []
    
    results = model(img, verbose=False)
    detections = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]
            
            if class_name in TRASH_CLASSES and confidence > CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({
                    'class': class_name,
                    'confidence': round(confidence * 100, 2),
                    'bbox': (x1, y1, x2, y2)
                })
    
    if detections:
        max_confidence = max([d['confidence'] for d in detections])
        types = list(set([d['class'] for d in detections]))
        return True, max_confidence, types, len(detections), detections
    
    return False, 0, [], 0, []

def draw_detections_on_image(image_path, detections, output_path, is_correct):
    """
    Draw bounding boxes on image and save
    
    Args:
        image_path: Path to input image
        detections: List of detection dictionaries
        output_path: Path to save annotated image
        is_correct: Boolean indicating if prediction was correct
    
    Returns:
        str: Path to annotated image
    """
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # Choose color based on correctness
    box_color = BOX_COLOR_CORRECT if is_correct else BOX_COLOR_INCORRECT
    
    # Draw detections
    for detection in detections:
        x1, y1, x2, y2 = detection['bbox']
        class_name = detection['class']
        confidence = detection['confidence']
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, BOX_THICKNESS)
        
        # Draw label with background
        label = f"{class_name}: {confidence:.1f}%"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, FONT, FONT_SCALE, FONT_THICKNESS
        )
        
        cv2.rectangle(
            image,
            (x1, y1 - text_height - 10),
            (x1 + text_width, y1),
            box_color,
            -1
        )
        
        cv2.putText(
            image,
            label,
            (x1, y1 - 5),
            FONT,
            FONT_SCALE,
            (255, 255, 255),  # White text
            FONT_THICKNESS
        )
    
    # Add correctness indicator
    status_text = "✓ CORRECT" if is_correct else "✗ INCORRECT"
    status_color = BOX_COLOR_CORRECT if is_correct else BOX_COLOR_INCORRECT
    
    cv2.rectangle(image, (10, 10), (250, 60), status_color, -1)
    cv2.putText(
        image,
        status_text,
        (20, 45),
        FONT,
        1.0,
        (255, 255, 255),
        2
    )
    
    cv2.imwrite(output_path, image)
    return output_path

# ============================================
# MODEL TESTING FUNCTIONS
# ============================================

def test_model():
    """
    Test the model on all images and calculate accuracy
    
    Returns:
        dict: Test results including score, accuracy, and individual results
    """
    from ultralytics import YOLO
    
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    
    # Get image lists
    trash_images = get_image_files(TRASH_IMAGES_DIR)
    no_trash_images = get_image_files(NO_TRASH_IMAGES_DIR)
    
    total_images = len(trash_images) + len(no_trash_images)
    
    if total_images == 0:
        raise Exception("No images found in test directories!")
    
    print(f"\n{'='*60}")
    print(f"Testing Model Accuracy")
    print(f"{'='*60}")
    print(f"Images with trash: {len(trash_images)}")
    print(f"Images without trash: {len(no_trash_images)}")
    print(f"Total images: {total_images}")
    print(f"{'='*60}\n")
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'model_path': MODEL_PATH,
        'confidence_threshold': CONFIDENCE_THRESHOLD,
        'total_images': total_images,
        'images_with_trash': len(trash_images),
        'images_without_trash': len(no_trash_images),
        'correct_predictions': 0,
        'incorrect_predictions': 0,
        'true_positives': 0,   # Correctly identified trash
        'true_negatives': 0,   # Correctly identified no trash
        'false_positives': 0,  # Incorrectly said trash (was clean)
        'false_negatives': 0,  # Incorrectly said no trash (had trash)
        'trash_images_results': [],
        'no_trash_images_results': []
    }
    
    # Test images WITH trash (should detect trash)
    print("Testing images WITH trash...")
    for idx, image_path in enumerate(trash_images, 1):
        print(f"  [{idx}/{len(trash_images)}] {os.path.basename(image_path)}...", end=' ')
        
        has_trash, confidence, types, count, detections = detect_trash_in_image(image_path, model)
        
        is_correct = has_trash  # Should detect trash
        
        if is_correct:
            results['correct_predictions'] += 1
            results['true_positives'] += 1
            print("✓ CORRECT")
        else:
            results['incorrect_predictions'] += 1
            results['false_negatives'] += 1
            print("✗ MISSED")
        
        # Save annotated image
        output_filename = f"trash_{idx}_{os.path.basename(image_path)}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        if has_trash:
            draw_detections_on_image(image_path, detections, output_path, is_correct)
        else:
            # Copy original image with "MISSED" label
            img = cv2.imread(image_path)
            cv2.rectangle(img, (10, 10), (250, 60), BOX_COLOR_INCORRECT, -1)
            cv2.putText(img, "✗ MISSED TRASH", (20, 45), FONT, 0.8, (255, 255, 255), 2)
            cv2.imwrite(output_path, img)
        
        results['trash_images_results'].append({
            'filename': os.path.basename(image_path),
            'detected_trash': has_trash,
            'confidence': confidence,
            'types': types,
            'count': count,
            'is_correct': is_correct,
            'output_image': output_filename
        })
    
    # Test images WITHOUT trash (should NOT detect trash)
    print("\nTesting images WITHOUT trash...")
    for idx, image_path in enumerate(no_trash_images, 1):
        print(f"  [{idx}/{len(no_trash_images)}] {os.path.basename(image_path)}...", end=' ')
        
        has_trash, confidence, types, count, detections = detect_trash_in_image(image_path, model)
        
        is_correct = not has_trash  # Should NOT detect trash
        
        if is_correct:
            results['correct_predictions'] += 1
            results['true_negatives'] += 1
            print("✓ CORRECT")
        else:
            results['incorrect_predictions'] += 1
            results['false_positives'] += 1
            print("✗ FALSE ALARM")
        
        # Save annotated image
        output_filename = f"clean_{idx}_{os.path.basename(image_path)}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        if has_trash:
            # False positive - draw detections with red boxes
            draw_detections_on_image(image_path, detections, output_path, is_correct)
        else:
            # True negative - copy with green checkmark
            img = cv2.imread(image_path)
            cv2.rectangle(img, (10, 10), (250, 60), BOX_COLOR_CORRECT, -1)
            cv2.putText(img, "✓ NO TRASH", (20, 45), FONT, 0.8, (255, 255, 255), 2)
            cv2.imwrite(output_path, img)
        
        results['no_trash_images_results'].append({
            'filename': os.path.basename(image_path),
            'detected_trash': has_trash,
            'confidence': confidence,
            'types': types,
            'count': count,
            'is_correct': is_correct,
            'output_image': output_filename
        })
    
    # Calculate final metrics
    results['score'] = results['correct_predictions']
    results['max_score'] = total_images
    results['accuracy'] = round((results['correct_predictions'] / total_images) * 100, 2)
    
    # Calculate precision and recall
    if (results['true_positives'] + results['false_positives']) > 0:
        results['precision'] = round(
            results['true_positives'] / (results['true_positives'] + results['false_positives']) * 100, 
            2
        )
    else:
        results['precision'] = 0
    
    if (results['true_positives'] + results['false_negatives']) > 0:
        results['recall'] = round(
            results['true_positives'] / (results['true_positives'] + results['false_negatives']) * 100,
            2
        )
    else:
        results['recall'] = 0
    
    # Save results to JSON
    with open(RESULTS_JSON, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"TEST COMPLETE!")
    print(f"{'='*60}")
    print(f"Score: {results['score']}/{results['max_score']} ({results['accuracy']}% accuracy)")
    print(f"Correct Predictions: {results['correct_predictions']}")
    print(f"Incorrect Predictions: {results['incorrect_predictions']}")
    print(f"\nDetailed Metrics:")
    print(f"  True Positives (Found Trash): {results['true_positives']}")
    print(f"  True Negatives (Found No Trash): {results['true_negatives']}")
    print(f"  False Positives (False Alarms): {results['false_positives']}")
    print(f"  False Negatives (Missed Trash): {results['false_negatives']}")
    print(f"  Precision: {results['precision']}%")
    print(f"  Recall: {results['recall']}%")
    print(f"{'='*60}\n")
    
    return results

# ============================================
# FLASK ROUTES
# ============================================

@app.route('/')
def home():
    return render_template('model_test.html')

@app.route('/run-test', methods=['POST'])
def run_test():
    """Run the model test"""
    try:
        create_directories()
        results = test_model()
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get-results')
def get_results():
    """Get the most recent test results"""
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON, 'r') as f:
            return jsonify(json.load(f))
    return jsonify({'error': 'No results found'}), 404

@app.route('/get-image/<path:filename>')
def get_image(filename):
    """Serve an annotated image"""
    from flask import send_from_directory
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == '__main__':
    create_directories()
    print("=" * 70)
    print("AI MODEL ACCURACY TESTER")
    print("=" * 70)
    print(f"Model: {MODEL_PATH}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Trash Images Directory: {TRASH_IMAGES_DIR}")
    print(f"No Trash Images Directory: {NO_TRASH_IMAGES_DIR}")
    print("=" * 70)
    print("\n🚀 Server starting at http://localhost:5000")
    print("\nPlace your test images in:")
    print(f"  - {TRASH_IMAGES_DIR}/ (images WITH trash)")
    print(f"  - {NO_TRASH_IMAGES_DIR}/ (images WITHOUT trash)")
    print("\nThen click 'Run Test' in the web interface!\n")
    app.run(debug=True, port=5000, host='127.0.0.1')