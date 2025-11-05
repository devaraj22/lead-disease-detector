import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
from PIL import Image
import os

# Configuration
IMG_SIZE = 224
MODEL_PATH = r'D:\leaf-disease-detector\models\simple_model.keras'  # FIXED
CLASS_INDICES_PATH = 'models/class_indices.npy'

# Disease mapping (simplified for binary + disease name)
DISEASE_MAPPING = {
    'healthy': 'Healthy',
    'rust': 'Rust',
    'blight': 'Blight',
    'spot': 'Leaf Spot',
    'scab': 'Scab',
    'mold': 'Mold',
    'wilt': 'Wilt',
    'curl': 'Leaf Curl',
    'mosaic': 'Mosaic Virus'
}

def check_image_quality(image):
    """
    Check if image is blurry or blank
    Returns: (is_valid, error_message)
    """
    # Convert to grayscale for analysis
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Check if image is blank (too dark or too bright)
    mean_intensity = np.mean(gray)
    if mean_intensity < 10:
        return False, "Error: Image is too dark or blank"
    if mean_intensity > 250:
        return False, "Error: Image is too bright or blank"
    
    # Check if image is blurry using Laplacian variance
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 100:  # Threshold for blur detection
        return False, "Error: Image is too blurry"
    
    # Check image size
    if image.shape[0] < 50 or image.shape[1] < 50:
        return False, "Error: Image resolution too low"
    
    return True, "Image quality acceptable"

def load_model():
    """
    Load the trained model and class indices
    """
    try:
        model = keras.models.load_model(MODEL_PATH)
        class_indices = np.load(CLASS_INDICES_PATH, allow_pickle=True).item()
        
        # Invert class indices (index -> class name)
        idx_to_class = {v: k for k, v in class_indices.items()}
        
        return model, idx_to_class
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def preprocess_image(image_path):
    """
    Preprocess image for prediction
    Returns: (preprocessed_image, original_image, error_message)
    """
    try:
        # Check if file exists
        if not os.path.exists(image_path):
            return None, None, "Error: Image file not found"
        
        # Read image
        image = cv2.imread(image_path)
        
        if image is None:
            return None, None, "Error: Unable to read image file"
        
        # Check image quality
        # is_valid, quality_msg = check_image_quality(image)
        # if not is_valid:
        #     return None, None, quality_msg
        is_valid, quality_msg = True, "Image quality acceptable"
        
        # Resize and preprocess
        image_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        image_normalized = image_rgb / 255.0
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch, image, None
        
    except Exception as e:
        return None, None, f"Error processing image: {str(e)}"

def extract_disease_info(class_name):
    """
    Extract disease information from class name
    Returns: (status, disease_name)
    """
    class_name_lower = class_name.lower()
    
    # Check if healthy
    if 'healthy' in class_name_lower:
        return "Healthy", None
    
    # Extract disease name
    disease_name = "Unknown Disease"
    
    for key, value in DISEASE_MAPPING.items():
        if key in class_name_lower:
            disease_name = value
            break
    
    # If no specific disease found, use the class name itself
    if disease_name == "Unknown Disease":
        # Extract disease part (usually after plant name)
        parts = class_name.split('___')  # PlantVillage uses ___ as separator
        if len(parts) > 1:
            disease_name = parts[1].replace('_', ' ').title()
    
    return "Diseased", disease_name

def predict_disease(image_path, confidence_threshold=0.5):
    """
    Predict disease from leaf image
    """
    print(f"\nAnalyzing image: {image_path}")
    print("-" * 50)
    
    # Load model
    model, idx_to_class = load_model()
    if model is None:
        print("Error: Model not loaded. Please train the model first.")
        return
    
    # Preprocess image
    processed_image, original_image, error_msg = preprocess_image(image_path)
    
    if error_msg:
        print(error_msg)
        return
    
    # Make prediction
    predictions = model.predict(processed_image, verbose=0)
    predicted_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_idx]
    
    # Get class name
    predicted_class = idx_to_class[predicted_idx]
    
    # Extract disease information
    status, disease_name = extract_disease_info(predicted_class)
    
    # Display result in required format
    print(f"Confidence: {confidence*100:.2f}%")
    
    if confidence < confidence_threshold:
        print("Result: Uncertain")
        print("Error: Low confidence prediction. Please provide a clearer image.")
    else:
        if status == "Healthy":
            print("Result: Healthy")
        else:
            print(f"Result: Diseased, Disease: {disease_name}")
    
    print("-" * 50)

def batch_predict(image_folder):
    """
    Predict diseases for multiple images in a folder
    """
    supported_formats = ['.jpg', '.jpeg', '.png', '.bmp']
    
    image_files = [
        f for f in os.listdir(image_folder)
        if os.path.splitext(f)[1].lower() in supported_formats
    ]
    
    if not image_files:
        print(f"No images found in {image_folder}")
        return
    
    print(f"\nProcessing {len(image_files)} images...")
    print("=" * 50)
    
    for image_file in image_files:
        image_path = os.path.join(image_folder, image_file)
        predict_disease(image_path)

if __name__ == "__main__":
    # Example usage
    test_image = "test_images/sample_leaf.jpg"
    
    if os.path.exists(test_image):
        predict_disease(test_image)
    else:
        print(f"Test image not found: {test_image}")
        print("\nPlease provide image path:")
        print("Usage: python predict.py")
