import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import mixed_precision
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
import os
import numpy as np
import matplotlib.pyplot as plt

# GPU Configuration
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU: {len(gpus)} device(s) available")
    except RuntimeError as e:
        print(e)

# Enable mixed precision for RTX 2050 Tensor Cores
mixed_precision.set_global_policy('mixed_float16')

# Optimized Configuration for RTX 2050 (4GB VRAM)
IMG_SIZE = 224
BATCH_SIZE = 16  # Optimized for 4GB VRAM
EPOCHS = 25


DATASET_PATH = r"D:\leaf-disease-detector\models\archive (1)\plantvillage dataset\color"
MODEL_SAVE_PATH = r'D:\leaf-disease-detector\models\leaf_disease_model.keras'  # FIXED: Must end with .keras

def create_cnn_model(num_classes):
    """
    Create CNN model for leaf disease classification
    """
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        # Fourth Convolutional Block
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        
        # Flatten and Dense Layers
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')  # FIXED: Dynamic number of classes
    ])
    
    return model

def prepare_data_generators():
    """
    Prepare data generators with augmentation for training
    """
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # 20% for validation
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )
    
    # Validation generator
    validation_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    return train_generator, validation_generator

def train_model():
    """
    Train the CNN model
    """
    print("\nPreparing data generators...")
    train_gen, val_gen = prepare_data_generators()
    
    # Get number of classes from the generator
    class_indices = train_gen.class_indices
    num_classes = len(class_indices)
    
    print(f"\nTotal classes detected: {num_classes}")
    print(f"Classes: {list(class_indices.keys())[:5]}...")  # Show first 5 classes
    
    # FIXED: Check if we have enough classes
    if num_classes < 2:
        print("\n❌ ERROR: Not enough classes detected!")
        print(f"Current dataset path: {DATASET_PATH}")
        print("\nYour folder structure should look like:")
        print("D:\\leaf-disease-detector\\models\\archive (1)\\plantvillage dataset\\color\\")
        print("├── Apple___Apple_scab")
        print("│   ├── image1.jpg")
        print("│   ├── image2.jpg")
        print("├── Apple___Black_rot")
        print("│   ├── image1.jpg")
        print("│   ├── image2.jpg")
        print("├── ... (more disease folders)")
        return None, None
    
    # Save class indices for later use
    np.save('models/class_indices.npy', class_indices)
    
    print(f"\nCreating model with {num_classes} output classes...")
    model = create_cnn_model(num_classes)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    print("\nStarting training...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Plot training history
    plot_training_history(history)
    
    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    return model, history

def plot_training_history(history):
    """
    Plot training and validation accuracy/loss
    """
    plt.figure(figsize=(12, 4))
    
    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('models/training_history.png')  # FIXED: Added .png extension
    print("\nTraining history plot saved to models/training_history.png")

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    
    # Verify dataset path exists
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ ERROR: Dataset path does not exist!")
        print(f"Looking for: {DATASET_PATH}")
        print("\nPlease check your dataset location.")
    else:
        print(f"✅ Dataset path found: {DATASET_PATH}")
        
        # List subdirectories in dataset path
        subdirs = [d for d in os.listdir(DATASET_PATH) 
                   if os.path.isdir(os.path.join(DATASET_PATH, d))]
        print(f"✅ Found {len(subdirs)} subdirectories (classes)")
        
        if len(subdirs) < 2:
            print("\n❌ ERROR: Need at least 2 class folders in dataset path!")
            print(f"Current subdirectories: {subdirs}")
        else:
            # Train the model
            model, history = train_model()
            
            if model is not None:
                print("\n" + "="*50)
                print("Training completed successfully!")
                print("="*50)
