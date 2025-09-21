import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0, ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk
from tkinter import filedialog
from sklearn.metrics import confusion_matrix

# GUI for dataset selection
def select_dataset():
    root = tk.Tk()
    root.withdraw()
    folder_selected = filedialog.askdirectory(title="Select Dataset Folder")
    if not folder_selected:
        raise FileNotFoundError("No dataset folder selected. Please select a valid dataset folder.")
    return folder_selected

data_dir = select_dataset()

# Parameters
img_size = (224, 224)
batch_size = 32
epochs = 10  # Reduced for testing purposes

# Data Preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    brightness_range=[0.8, 1.2],
    channel_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_data = datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='training')

val_data = datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='validation',
    shuffle=False)

# Model Definitions
def build_cnn():
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_efficientnet():
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_rcnn():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = True
    for layer in base_model.layers[:100]:
        layer.trainable = False
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    optimizer = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model



# Plot Confusion Matrix
def plot_confusion_matrix(model, val_data, model_name):
    y_true = val_data.classes
    y_pred = (model.predict(val_data) > 0.5).astype("int32").flatten()
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.show()

# Callbacks
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
lr_schedule = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)

# Train & Evaluate
def train_and_evaluate(model, name):
    print(f"Training {name}...")
    history = model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=[early_stopping, lr_schedule])
    test_loss, test_acc = model.evaluate(val_data)
    val_acc = history.history['val_accuracy'][-1]
    print(f"{name} Test Accuracy: {test_acc:.4f}")
    print(f"{name} Validation Accuracy: {val_acc:.4f}")
    model.save(f"{name}.keras")
    plot_confusion_matrix(model, val_data, name)
    return history, test_acc, val_acc

# Build models
cnn_model = build_cnn()
efficientnet_model = build_efficientnet()
rcnn_model = build_rcnn()

# Train models
cnn_history, cnn_acc, cnn_val_acc = train_and_evaluate(cnn_model, "CNN")
efficientnet_history, efficientnet_acc, efficientnet_val_acc = train_and_evaluate(efficientnet_model, "EfficientNetB0")
rcnn_history, rcnn_acc, rcnn_val_acc = train_and_evaluate(rcnn_model, "RCNN")

# Final Comparison
print("\n--- Final Validation Accuracy Comparison ---")
print(f"CNN:                {cnn_val_acc:.4f}")
print(f"EfficientNetB0:     {efficientnet_val_acc:.4f}")
print(f"RCNN (ResNet50):    {rcnn_val_acc:.4f}")
