import zipfile
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.applications.resnet_v2 import preprocess_input
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from keras_cv.losses import FocalLoss

# Enable mixed precision training
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Extract dataset
zip_file = "/content/Merged_Dataset.zip"
extract_path = "/content/data"
with zipfile.ZipFile(zip_file, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

# Define dataset path and categories
path = os.path.join(extract_path, "Merged_Dataset")
categories = ['Glass', 'Shoes', 'Clothes', 'Trash', 'Plastic', 'Paper', 'Metal', 'Cardboard', 'Biological', 'Battery']

# Load dataset into DataFrame
filename_list, category_list = [], []
for category in categories:
    category_path = os.path.join(path, category)
    if os.path.exists(category_path):
        filenames = os.listdir(category_path)
        filename_list.extend([os.path.join(category, fname) for fname in filenames])
        category_list.extend([category] * len(filenames))
    else:
        print(f"Warning: Category folder not found: {category_path}")

df = pd.DataFrame({'filename': filename_list, 'category': category_list})
if df.empty:
    raise ValueError("Error: No data found in the dataset directories. Check extraction path.")

df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle dataset

# Visualize class distribution
plt.figure(figsize=(10,5))
sns.countplot(x=df["category"])
plt.xticks(rotation=45)
plt.title("Class Distribution")
plt.show()

# Stratified Train-Val Split
df_train, df_val = train_test_split(df, test_size=0.2, stratify=df['category'], random_state=42)

# Compute Class Weights for Imbalanced Data
class_weights = compute_class_weight('balanced', classes=np.unique(df_train['category']), y=df_train['category'])
class_weights_dict = {i: weight for i, weight in enumerate(class_weights)}

# Image Data Generators
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.7, 1.3],
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

df_train['category'] = df_train['category'].astype(str)
df_val['category'] = df_val['category'].astype(str)

train_generator = train_datagen.flow_from_dataframe(
    df_train,
    directory=path,
    x_col='filename',
    y_col='category',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)
val_generator = val_datagen.flow_from_dataframe(
    df_val,
    directory=path,
    x_col='filename',
    y_col='category',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# Load Pretrained Model
base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base model for initial training

# Build Model
model = models.Sequential([
    base_model,
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

# Compile Model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss=FocalLoss(from_logits=True),
              metrics=['accuracy'])

# Callbacks
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train Model (Phase 1 - Freeze Base Model)
history = model.fit(train_generator, epochs=7, validation_data=val_generator, class_weight=class_weights_dict, callbacks=[lr_scheduler, early_stopping])

# Fine-Tuning (Phase 2 - Unfreeze Last 50 Layers)
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False  # Keep earlier layers frozen

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss=FocalLoss(from_logits=True),
              metrics=['accuracy'])

history_fine = model.fit(train_generator, epochs=7, validation_data=val_generator, class_weight=class_weights_dict, callbacks=[lr_scheduler, early_stopping])

# Save Model in Pickle Format
with open('resnet50v2_waste_classifier.pkl', 'wb') as file:
    pickle.dump(model, file)

# Evaluate Model
test_loss, test_acc = model.evaluate(val_generator)
print(f'Test Accuracy: {test_acc*100:.3f}%')
