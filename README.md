# 🐱🐶 Cats vs Dogs Image Classification

## 📌 Project Overview

This project demonstrates a **simple image classification model** using **TensorFlow/Keras** to classify images of cats and dogs.

The pipeline includes:
- Loading the `cats_vs_dogs` dataset using TensorFlow Datasets
- Preprocessing and resizing images
- Building a Convolutional Neural Network
- Training with early stopping
- Evaluating the model with accuracy and a confusion matrix
- Visualizing sample predictions

---

## ⚙️ How It Works

### 1️⃣ Dataset

```python
import tensorflow_datasets as tfds
(ds_train, ds_val), info = tfds.load(
    'cats_vs_dogs',
    split=['train[:30%]', 'train[80%:]'],
    as_supervised=True,
    with_info=True
)
```

### 2️⃣ Preprocessing

Images are resized to 150x150 and normalized:

```python
IMG_SIZE = 150

def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    return image, label

train_ds = ds_train.map(preprocess).batch(32)
val_ds = ds_val.map(preprocess).batch(32)
```

### 3️⃣ Model Architecture

Simple CNN with 3 convolutional layers and 3 dense layers:

```python
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3), padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(2, activation='softmax')
])
```

### 4️⃣ Compile and Train

```python
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=[early_stop])
```

### 5️⃣ Evaluate and Visualize

- **Accuracy** on training and validation sets
- **Predictions** on sample images
- **Confusion matrix** to analyze performance

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# Predictions on validation set
# Confusion matrix
# Sample images with predicted labels
```

---

## 🛠️ Requirements

- Python 3.x
- TensorFlow
- TensorFlow Datasets
- NumPy
- Matplotlib
- scikit-learn

Install dependencies:

```bash
pip install tensorflow tensorflow-datasets numpy matplotlib scikit-learn
```

---

## 🎯 Learning Objectives

- Build a CNN for binary image classification
- Preprocess images using TensorFlow
- Train with early stopping
- Evaluate model performance with accuracy and confusion matrix
- Visualize predictions

---

This project is a simple starting point for image classification tasks and can be extended with data augmentation, more complex architectures, or transfer learning.

