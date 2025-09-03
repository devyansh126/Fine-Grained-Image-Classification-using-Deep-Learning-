# =============================================================================
# LIBRARIES AND SETUP
# =============================================================================
import tensorflow as tf
from tensorflow.keras.datasets import cifar100
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization,
    GlobalAveragePooling2D, Input, Lambda
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import time

# =============================================================================
# MAIN EXECUTION SCRIPT
# =============================================================================

# --- Define Parameters ---
NUM_CLASSES = 100
BATCH_SIZE = 128
EPOCHS_CUSTOM_CNN = 50
EPOCHS_TRANSFER_HEAD = 15
EPOCHS_TRANSFER_FINETUNE = 15
IMG_SHAPE = (32, 32, 3)
RANDOM_STATE = 42

# --- Task 1 & 2: Load and Preprocess Data ---
print("--- Task 1 & 2: Loading and Preprocessing Data ---")
(x_train_full, y_train_full), (x_test, y_test) = cifar100.load_data()

# IMPORTANT: Keep data as uint8 [0-255] for ResNet preprocessing.
# A separate, scaled copy will be made for the custom CNN.
y_train_full_cat = to_categorical(y_train_full, NUM_CLASSES)
y_test_cat = to_categorical(y_test, NUM_CLASSES)

# Split data before creating different preprocessing versions
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full_cat, test_size=0.2, random_state=RANDOM_STATE
)

print(f"Training images shape: {x_train.shape}")
print(f"Validation images shape: {x_val.shape}")
print(f"Test images shape: {x_test.shape}")


# --- Data Augmentation ---
# This generator will be used for both models, but the pixel data will be
# preprocessed differently for each.
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)

print("--- Data Ready ---")

# --- Task 3 & 5: Custom CNN ---
print("\n--- Task 3 & 5: Building and Training Custom CNN ---")

# Create a scaled version of the data ONLY for the custom model
x_train_scaled = x_train.astype('float32') / 255.0
x_val_scaled = x_val.astype('float32') / 255.0
x_test_scaled = x_test.astype('float32') / 255.0

datagen.fit(x_train_scaled)

custom_model = Sequential([
    Input(shape=IMG_SHAPE),
    Conv2D(64, (3, 3), activation='relu', padding='same'), BatchNormalization(),
    Conv2D(64, (3, 3), activation='relu', padding='same'), BatchNormalization(),
    MaxPooling2D((2, 2)), Dropout(0.3),
    Conv2D(128, (3, 3), activation='relu', padding='same'), BatchNormalization(),
    Conv2D(128, (3, 3), activation='relu', padding='same'), BatchNormalization(),
    MaxPooling2D((2, 2)), Dropout(0.4),
    Flatten(),
    Dense(512, activation='relu'), BatchNormalization(), Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])
custom_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
custom_model.summary()

lr_scheduler_custom = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
early_stopper_custom = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)

start_time_custom = time.time()
history_custom = custom_model.fit(
    datagen.flow(x_train_scaled, y_train, batch_size=BATCH_SIZE),
    steps_per_epoch=len(x_train) // BATCH_SIZE,
    epochs=EPOCHS_CUSTOM_CNN,
    validation_data=(x_val_scaled, y_val),
    callbacks=[lr_scheduler_custom, early_stopper_custom]
)
end_time_custom = time.time()
print(f"Custom CNN training finished in {end_time_custom - start_time_custom:.2f} seconds.")

# --- Task 4 & 5: Transfer Learning ---
print("\n--- Task 4 & 5: Building and Training Transfer Learning Model ---")
# Use the original, unscaled data [0-255] for this model
datagen.fit(x_train)

inputs = Input(shape=IMG_SHAPE)
# CLEAN FIX: Add the official ResNet50 preprocessing layer.
# This handles the specific scaling and channel ordering ResNet50 expects.
x = Lambda(preprocess_input)(inputs)
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=IMG_SHAPE)
base_model.trainable = False

# Keras handles the training mode automatically during .fit() and .evaluate().
x = base_model(x) 
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
outputs = Dense(NUM_CLASSES, activation='softmax')(x)
transfer_model = Model(inputs, outputs)

# --- Stage 1: Training Classifier Head ---
print("\n--- Stage 1: Training Classifier Head ---")
transfer_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                       loss='categorical_crossentropy',
                       metrics=['accuracy'])
transfer_model.summary()
early_stopper_head = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
start_time_transfer = time.time()
history_head = transfer_model.fit(
    datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
    steps_per_epoch=len(x_train) // BATCH_SIZE,
    epochs=EPOCHS_TRANSFER_HEAD,
    validation_data=(x_val, y_val),
    callbacks=[early_stopper_head]
)

# --- Stage 2: Fine-Tuning Top Layers ---
print("\n--- Stage 2: Fine-Tuning Top Layers ---")
base_model.trainable = True
fine_tune_at = 143
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False
transfer_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                       loss='categorical_crossentropy',
                       metrics=['accuracy'])
transfer_model.summary()
early_stopper_finetune = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1)
history_finetune = transfer_model.fit(
    datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
    steps_per_epoch=len(x_train) // BATCH_SIZE,
    epochs=EPOCHS_TRANSFER_FINETUNE,
    validation_data=(x_val, y_val),
    callbacks=[early_stopper_finetune]
)
end_time_transfer = time.time()
print(f"Transfer learning finished in {end_time_transfer - start_time_transfer:.2f} seconds.")

# --- Task 6 & 7: Evaluation, Analysis, and Interpretation ---
print("\n--- Task 6 & 7: Evaluating Models and Analyzing Results ---")

# --- Final Model Evaluation ---
print("\n--- Evaluating Custom CNN Model ---")
custom_loss, custom_acc = custom_model.evaluate(x_test_scaled, y_test_cat, verbose=0)
print(f"Custom CNN Test Accuracy: {custom_acc:.4f}")

print("\n--- Evaluating Transfer Learning Model ---")
transfer_loss, transfer_acc = transfer_model.evaluate(x_test, y_test_cat, verbose=0)
print(f"Transfer Learning Model Test Accuracy: {transfer_acc:.4f}")

# --- Classification Reports ---
y_true_labels = np.argmax(y_test_cat, axis=1)
y_pred_custom_labels = np.argmax(custom_model.predict(x_test_scaled), axis=1)
y_pred_transfer_labels = np.argmax(transfer_model.predict(x_test), axis=1)

print("\n--- Classification Report for Custom CNN ---")
print(classification_report(y_true_labels, y_pred_custom_labels, zero_division=0))
print("\n--- Classification Report for Transfer Learning Model ---")
print(classification_report(y_true_labels, y_pred_transfer_labels, zero_division=0))

# --- Training History Visualization ---
def plot_training_history(history_dict, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(f'Training Dynamics for {model_name}', fontsize=16)
    ax1.plot(history_dict['accuracy'], label='Train Accuracy')
    ax1.plot(history_dict['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(history_dict['loss'], label='Train Loss')
    ax2.plot(history_dict['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    plt.show()

# Combine histories for plotting transfer learning
history_transfer_combined = {}
for key in history_head.history.keys():
    history_transfer_combined[key] = history_head.history[key] + history_finetune.history[key]

plot_training_history(history_custom.history, "Custom CNN")
plot_training_history(history_transfer_combined, "Transfer Learning Model")

# --- Confusion Matrix Visualization ---
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(18, 15))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix for {model_name}', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

print("\nGenerating Confusion Matrices...")
plot_confusion_matrix(y_true_labels, y_pred_custom_labels, "Custom CNN")
plot_confusion_matrix(y_true_labels, y_pred_transfer_labels, "Transfer Learning Model")

print("\n--- Project Complete ---")
