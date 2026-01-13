# src/train.py
import os
import json
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

# --------------------------
# Paths (change if you need)
# --------------------------
ROOT = os.path.dirname(os.path.dirname(__file__))  # repo/src/.. -> repo/
DATA_DIR = os.path.join(ROOT, 'data')              # repo/data/
TRAIN_DIR = os.path.join(DATA_DIR, 'Train')        # repo/data/Train/
VAL_DIR   = os.path.join(DATA_DIR, 'Validation')   # repo/data/Validation/
MODEL_DIR = os.path.join(ROOT, 'backend', 'model') # repo/backend/model/
os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------
# Hyperparameters
# --------------------------
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4

# --------------------------
# Data generators
# --------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = train_generator.num_classes
print(f"Training samples: {train_generator.samples}, Validation samples: {val_generator.samples}, Classes: {num_classes}")

# --------------------------
# Model (simple CNN)
# --------------------------
def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=3):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(2,2),

        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2,2),

        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2,2),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    return model

model = build_cnn(num_classes=num_classes)
model.compile(optimizer=Adam(learning_rate=LR), loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --------------------------
# Callbacks
# --------------------------
checkpoint_path = os.path.join(MODEL_DIR, 'crop_model.h5')
checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1)
early = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)

# --------------------------
# Train
# --------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[checkpoint, early],
    verbose=1
)

# Save final model too (optional)
final_path = os.path.join(MODEL_DIR, 'crop_model_final.h5')
model.save(final_path)

# --------------------------
# Save labels mapping
# --------------------------
# Keras generator class_indices: { 'class_name': index }
labels = {v: k for k, v in train_generator.class_indices.items()}  # index -> label
labels_path = os.path.join(MODEL_DIR, 'labels.json')
with open(labels_path, 'w') as f:
    json.dump(labels, f, indent=2)
print("Saved model(s) and labels to:", MODEL_DIR)
