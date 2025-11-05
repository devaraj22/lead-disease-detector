import tensorflow as tf
import numpy as np
import os

# Create a simple model for testing
def create_simple_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')  # Simple binary classification
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Create dummy class indices
    class_indices = {'healthy': 0, 'diseased': 1}
    
    # Save the model
    model.save('models/simple_model.keras')
    np.save('models/class_indices.npy', class_indices)
    
    print("Simple model created and saved!")
    print("Model path: models/simple_model.keras")
    print("Class indices saved: models/class_indices.npy")

if __name__ == "__main__":
    os.makedirs('models', exist_ok=True)
    create_simple_model()