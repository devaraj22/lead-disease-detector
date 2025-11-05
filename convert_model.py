import tensorflow as tf
import numpy as np
import os

# Paths
OLD_MODEL_PATH = r'D:\leaf-disease-detector\models\leaf_disease_model.keras'
NEW_MODEL_PATH = r'D:\leaf-disease-detector\models\leaf_disease_model_converted.keras'
CLASS_INDICES_PATH = 'models/class_indices.npy'

def convert_model():
    """
    Convert the existing model to be compatible with current TensorFlow version
    """
    print("Loading existing model...")
    try:
        # Load the existing model
        model = tf.keras.models.load_model(OLD_MODEL_PATH)
        print("Model loaded successfully!")
        
        # Save it in the new format
        print("Converting model to current TensorFlow format...")
        model.save(NEW_MODEL_PATH)
        print(f"Model converted and saved to {NEW_MODEL_PATH}")
        
        # Also copy the class indices
        if os.path.exists(CLASS_INDICES_PATH):
            print("Class indices found, keeping existing file")
        else:
            print("Class indices not found!")
            
        return True
        
    except Exception as e:
        print(f"Error converting model: {e}")
        return False

if __name__ == "__main__":
    convert_model()