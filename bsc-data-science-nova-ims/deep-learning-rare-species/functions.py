# -*- coding: utf-8 -*-
"""
utils.py
Helper functions for Deep Learning Project Group 9
"""

# --- IMPORTS ---
import os
import sys
import shutil
import random
import pickle
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
from tqdm import tqdm
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import f1_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input, GlobalAveragePooling2D
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.metrics import Metric, F1Score
from keras_tuner import HyperParameters, RandomSearch, Hyperband, BayesianOptimization
from keras_tuner.engine.hypermodel import HyperModel

import torch
import safetensors.torch
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
import open_clip
from open_clip.pretrained import get_pretrained_cfg, download_pretrained
from open_clip.model import build_model_from_openai_state_dict


# --- DATA CHECKS & PLOTTING ---

def check_missing_values(df):
    """
    Checks if a DataFrame has any missing (NaN) values and prints the result.

    Args:
        df: The pandas DataFrame to check.
    Return:
        None (Prints the list of columns with missing values).
    """
    missing_count = df.isna().sum()
    missing_columns = missing_count[missing_count > 0]
    if len(missing_columns) > 0:
        print(missing_columns)

def check_existence(filename, base_dir):
    """
    Checks if a specific file exists inside a base directory.

    Args:
        filename: Name of the file.
        base_dir: The folder where the file should be.
    Return:
        True if the file exists, False otherwise.
    """
    if pd.isna(filename):
        return False
    full_path = os.path.join(base_dir, str(filename))
    return os.path.exists(full_path)

def plot_chart(data_series, title, xlabel, ylabel, chart_type='hist', bins=20, figsize=(10, 6)):
    """
    Plots a simple chart (histogram or bar chart) from a pandas Series.

    Args:
        data_series: The data to plot.
        title: Title of the chart.
        xlabel: Label for the X-axis.
        ylabel: Label for the Y-axis.
        chart_type: 'hist' for histogram, 'bar' for bar chart.
        bins: Number of bins (only for histogram).
        figsize: Size of the figure (width, height).
    Return:
        None (Displays the plot).
    """
    plt.figure(figsize=figsize)
    if chart_type == 'hist':
        data_series.hist(bins=bins, edgecolor='black', alpha=0.7)
    elif chart_type == 'bar':
        data_series.sort_values(ascending=False).plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()

def plot_metrics_from_csv(csv_path):
    """
    Reads a CSV log file and plots Loss and F1-Score over epochs.

    Args:
        csv_path: Path to the CSV file containing training logs.
    Return:
        None (Displays the plots).
    """
    if not os.path.exists(csv_path):
        return
        
    data = pd.read_csv(csv_path)

    if 'epoch' not in data.columns:
        data['epoch'] = range(1, len(data) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    ax1.plot(data['epoch'], data['loss'], label='Train Loss', color='blue')
    if 'val_loss' in data.columns:
        ax1.plot(data['epoch'], data['val_loss'], label='Validation Loss', color='red', linestyle='--')

    ax1.set_title("Loss")
    ax1.set_xlabel("Epochs")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    col_f1 = 'f1_score' if 'f1_score' in data.columns else 'f1'
    col_val_f1 = 'val_f1_score' if 'val_f1_score' in data.columns else 'val_f1'

    if col_f1 in data.columns:
        ax2.plot(data['epoch'], data[col_f1], label='Train F1', color='blue')
    if col_val_f1 in data.columns:
        ax2.plot(data['epoch'], data[col_val_f1], label='Validation F1', color='red', linestyle='--')

    ax2.set_title("F1 Score")
    ax2.set_xlabel("Epochs")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.show()

def plot_history(csv_path):
    """
    Similar to plot_metrics, but plots 3 graphs: Loss, F1 Score, and Accuracy.

    Args:
        csv_path: Path to the CSV log file.
    Return:
        None (Displays the 3 plots).
    """
    if not os.path.exists(csv_path): return
    data = pd.read_csv(csv_path)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))

    ax1.plot(data['loss'], label='treino')
    if 'val_loss' in data.columns: ax1.plot(data['val_loss'], label='validation')
    ax1.set_title('loss')
    ax1.legend()

    col = 'f1_score' if 'f1_score' in data.columns else 'val_f1_score'
    if col in data.columns: ax2.plot(data[col], label='train f1')
    if 'val_f1_score' in data.columns: ax2.plot(data['val_f1_score'], label='validation f1')
    ax2.set_title('f1 score')
    ax2.legend()

    if 'accuracy' in data.columns: ax3.plot(data['accuracy'], label='train acc')
    if 'val_accuracy' in data.columns: ax3.plot(data['val_accuracy'], label='validaton acc')
    ax3.set_title('accuracy')
    ax3.legend()

    plt.show()

def plot_all_outliers(X, outlier_indices, y=None, class_names=None, max_display=1000):
    """
    Displays a grid of images identified as outliers.

    Args:
        X: Array of images.
        outlier_indices: List of indices pointing to the outlier images.
        y: Labels (optional).
        class_names: List of class names (optional).
        max_display: Maximum number of images to show.
    Return:
        None (Displays the images).
    """
    n = min(len(outlier_indices), max_display)
    if n == 0: return

    cols = 5
    rows = math.ceil(n / cols)

    plt.figure(figsize=(15, 3.5 * rows))

    for i in range(n):
        idx = outlier_indices[i]
        plt.subplot(rows, cols, i + 1)
        if X[idx].max() <= 1.0:
            plt.imshow((X[idx] * 255).astype('uint8'))
        else:
            plt.imshow(X[idx].astype('uint8'))
            
        title = f"Idx: {idx}"
        if y is not None and class_names is not None:
            label_idx = np.argmax(y[idx]) if len(y.shape) > 1 else y[idx]
            title += f"\n{class_names[label_idx]}"

        plt.title(title, color='red', fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def normalize_for_display(img):
    """
    Normalizes an image array to the 0-1 range for correct plotting.

    Args:
        img: The image array.
    Return:
        The normalized image array.
    """
    img_min = img.min()
    img_max = img.max()
    if img_max - img_min == 0:
        return img
    return (img - img_min) / (img_max - img_min)

def show_preprocessing_comparison(X_orig, X_gcn, X_lcn, y_labels, class_names, num_samples=3):
    """
    Plots a side-by-side comparison of Original, GCN, and LCN processed images.

    Args:
        X_orig: Original images.
        X_gcn: Globally Contrast Normalized images.
        X_lcn: Locally Contrast Normalized images.
        y_labels: Labels for the images.
        class_names: Names of the classes.
        num_samples: How many examples to show.
    Return:
        None (Displays the plot).
    """
    plt.figure(figsize=(15, 5 * num_samples))
    indices = random.sample(range(len(X_orig)), num_samples)

    for i, idx in enumerate(indices):
        if len(y_labels.shape) > 1:
            class_idx = np.argmax(y_labels[idx])
        else:
            class_idx = y_labels[idx]

        label_name = class_names[class_idx] if class_names is not None else str(class_idx)
        
        plt.subplot(num_samples, 3, i * 3 + 1)
        plt.imshow(X_orig[idx])
        plt.title(f"Original: {label_name}", fontsize=10)
        plt.axis('off')

        plt.subplot(num_samples, 3, i * 3 + 2)
        plt.imshow(normalize_for_display(X_gcn[idx]))
        plt.title("GCN (Global)", fontsize=10)
        plt.axis('off')

        plt.subplot(num_samples, 3, i * 3 + 3)
        plt.imshow(normalize_for_display(X_lcn[idx]))
        plt.title("LCN (Local)", fontsize=10)
        plt.axis('off')

    plt.tight_layout()
    plt.show()

def show_grayscale_comparison(X_orig, X_gray, y_labels, class_names, num_samples=3):
    """
    Plots a side-by-side comparison of Original RGB and Grayscale images.

    Args:
        X_orig: Original RGB images.
        X_gray: Grayscale images.
        y_labels: Labels.
        class_names: Class names.
        num_samples: Number of examples.
    Return:
        None (Displays the plot).
    """
    plt.figure(figsize=(10, 5 * num_samples))
    indices = random.sample(range(len(X_orig)), num_samples)

    for i, idx in enumerate(indices):
        if len(y_labels.shape) > 1:
            class_idx = np.argmax(y_labels[idx])
        else:
            class_idx = y_labels[idx]

        label_name = class_names[class_idx] if class_names is not None else str(class_idx)

        plt.subplot(num_samples, 2, i * 2 + 1)
        plt.imshow(X_orig[idx])
        plt.title(f"Original: {label_name}", fontsize=12)
        plt.axis('off')

        plt.subplot(num_samples, 2, i * 2 + 2)
        plt.imshow(X_gray[idx].squeeze(), cmap='gray')
        plt.title("Grayscale (1 Channel)", fontsize=12)
        plt.axis('off')

    plt.tight_layout()
    plt.show()


# --- DATA TRANSFORMATION ---

def save_data(data, path):
    """
    Saves a Python object to a file using pickle.

    Args:
        data: The object to save.
        path: Destination file path.
    Return:
        None.
    """
    folder = os.path.dirname(path)
    if not os.path.exists(folder):
        os.makedirs(folder)
    with open(path, 'wb') as f:
        pickle.dump(data, f)

def load_data(path):
    """
    Loads a Python object from a pickle file.

    Args:
        path: Path to the pickle file.
    Return:
        The loaded object, or None if the file doesn't exist.
    """
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None

def resize_N(path, size=224):
    """
    Loads an image from path and resizes it to a square.

    Args:
        path: File path of the image.
        size: Target width/height (default 224).
    Return:
        Numpy array of the resized image, or None if error.
    """
    try:
        img = Image.open(path).convert('RGB').resize((size, size))
        return np.array(img)
    except Exception:
        return None

def create_dataset_pickle(source_dir, output_path):
    """
    Reads all images from folders, resizes them, and saves them into a single pickle file.

    Args:
        source_dir: Directory containing subfolders with images.
        output_path: Path where the .pkl file will be saved.
    Return:
        None.
    """
    folders = sorted([d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))])
    X, y = [], []

    for idx, folder in enumerate(tqdm(folders)):
        folder_path = os.path.join(source_dir, folder)
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                path = os.path.join(folder_path, file)
                img = resize_N(path)
                if img is not None:
                    X.append(img)
                    y.append(idx)

    data = {'X': np.array(X), 'y': np.array(y), 'class_names': folders}
    save_data(data, output_path)

def create_data_generators(X_train, y_train, X_val, y_val, batch_size=32):
    """
    Creates Keras ImageDataGenerators for training (with augmentation) and validation.

    Args:
        X_train, y_train: Training data and labels.
        X_val, y_val: Validation data and labels.
        batch_size: Batch size.
    Return:
        Tuple (train_generator, val_generator).
    """
    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
        shear_range=0.1)

    val_datagen = ImageDataGenerator()

    train_gen = train_datagen.flow(X_train, y_train, batch_size=batch_size)
    val_gen = val_datagen.flow(X_val, y_val, batch_size=batch_size)

    return train_gen, val_gen


# --- DEDUPLICATION ---

def hash_image(img_path):
    """
    Computes a hash value for an image file. Used to identify duplicates.

    Args:
        img_path: Path to the image.
    Return:
        The hash value (int) or None if image can't be read.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img_bytes = img.tobytes()
    img_hash = hash(img_bytes)
    return img_hash

def scan_for_images(source_dir):
    """
    Scans a directory for images and groups duplicates by their hash.

    Args:
        source_dir: Directory to scan.
    Return:
        Tuple (image_data_dict, invalid_count).
        Dictionary format: {hash: (first_path, [duplicate_paths])}
    """
    image_data = {}
    invalid_count = 0

    for root, _, files in tqdm(list(os.walk(source_dir))):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = Path(root) / file
                img_hash = hash_image(img_path)
                if img_hash is not None:
                    if img_hash in image_data:
                        image_data[img_hash][1].append(img_path)
                    else:
                        image_data[img_hash] = (img_path, [])
                else:
                    invalid_count += 1
    return image_data, invalid_count

def copy_unique_images(image_data, source_dir, dest_dir):
    """
    Copies only the unique images from source to destination.

    Args:
        image_data: Dictionary returned by scan_for_images.
        source_dir: Original folder.
        dest_dir: Target folder for unique images.
    Return:
        None.
    """
    for img_hash, (original_path, _) in tqdm(image_data.items()):
        rel_path = original_path.relative_to(source_dir)
        new_path = Path(dest_dir) / rel_path
        new_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original_path, new_path)

def load_data_report(image_data, invalid_count):
    """
    Prints a statistical report about duplicates found.

    Args:
        image_data: Dictionary of images.
        invalid_count: Number of corrupted files.
    Return:
        None.
    """
    total_valid_images = sum(len(dups) + 1 for _, dups in image_data.values())
    unique_images = len(image_data)
    duplicates = total_valid_images - unique_images
    total_images = total_valid_images + invalid_count

    print(f"\nReport:")
    print(f"Total images found: {total_images}")
    print(f"Valid images processed: {total_valid_images}")
    print(f"Unique images: {unique_images}")
    print(f"Duplicates removed: {duplicates}")
    print(f"Invalid images: {invalid_count}")

def create_final_dataset(source_dir, dest_dir):
    """
    Runs the full pipeline to scan, identify duplicates, and copy unique images.

    Args:
        source_dir: Input folder.
        dest_dir: Output folder.
    Return:
        The image_data dictionary containing hash information.
    """
    image_data, invalid_count = scan_for_images(source_dir)
    copy_unique_images(image_data, source_dir, dest_dir)
    load_data_report(image_data, invalid_count)
    return image_data


# --- BIOCLIP & EMBEDDINGS ---

def configure_and_save_bioclip(source_code_path, destination_folder, model_name="ViT-B-32", tag="laion2b_s34b_b79k"):
    """
    Downloads and saves the OpenCLIP model weights.

    Args:
        source_code_path: Path to open_clip library code (if needed).
        destination_folder: Where to save the model.
        model_name: Name of the CLIP model.
        tag: Pretrained tag.
    Return:
        The loaded PyTorch model.
    """
    if source_code_path not in sys.path:
        sys.path.append(source_code_path)

    os.makedirs(destination_folder, exist_ok=True)
    cfg = get_pretrained_cfg(model_name, tag)
    checkpoint_path = download_pretrained(cfg=cfg, prefer_hf_hub=True)

    if checkpoint_path.endswith('.safetensors'):
        state_dict = safetensors.torch.load_file(checkpoint_path, device='cpu')
    else:
        state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    model = build_model_from_openai_state_dict(
        state_dict,
        quick_gelu=cfg.get('quick_gelu', False),
        cast_dtype=torch.float16)
    model.eval()
    filename = f"clip_{model_name.replace('-', '_').lower()}_full.pt"
    final_path = os.path.join(destination_folder, filename)
    torch.save(model, final_path)
    return model

def extract_embeddings(model, X_data, batch_size=32):
    """
    Uses the CLIP model to extract vector embeddings from a list of images.

    Args:
        model: Loaded PyTorch CLIP model.
        X_data: Numpy array of images.
        batch_size: Batch size for inference.
    Return:
        Numpy array of embeddings.
    """
    embeddings = []
    preprocess = Compose([
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),])

    for i in tqdm(range(0, len(X_data), batch_size)):
        batch_images = X_data[i : i + batch_size]
        batch_tensors = []
        for img in batch_images:
            if img.max() <= 1.0 and img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)
            elif img.dtype != np.uint8:
                img = img.astype(np.uint8)
            pil_img = Image.fromarray(img)
            batch_tensors.append(preprocess(pil_img))
        input_tensor = torch.stack(batch_tensors)

        with torch.no_grad():
            batch_features = model.encode_image(input_tensor)
            if isinstance(batch_features, tuple):
                batch_features = batch_features[0]
            batch_features /= batch_features.norm(dim=-1, keepdim=True)
        embeddings.append(batch_features.numpy())
    return np.vstack(embeddings)


# --- OUTLIER DETECTION & PRE-PROCESSING ---

def elbow_method(X, k=2):
    """
    Plots the K-Distance graph to help find the optimal Epsilon for DBSCAN.

    Args:
        X: Data points (embeddings).
        k: Number of neighbors.
    Return:
        None (Displays the plot).
    """
    neighbors = NearestNeighbors(n_neighbors=k)
    neighbors_fit = neighbors.fit(X)
    distances, indices = neighbors_fit.kneighbors(X)
    distances = np.sort(distances[:, k-1], axis=0)
    plt.figure(figsize=(10, 6))
    plt.plot(distances)
    plt.title(f"K-Distance Graph (k={k})")
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"Epsilon distance to {k}-th nearest neighbor")
    plt.grid(True)
    plt.show()

def find_outliers_per_class(embeddings, labels, class_list, eps=0.75, min_samples=3):
    """
    Uses DBSCAN on each class individually to find outlier images.

    Args:
        embeddings: Image embeddings.
        labels: Class labels.
        class_list: List of class names.
        eps: DBSCAN Epsilon parameter.
        min_samples: DBSCAN Min samples parameter.
    Return:
        Tuple (all_outliers_indices, stats_dictionary).
    """
    all_outliers = []
    outlier_stats = {}
    unique_labels = np.unique(labels)

    for label in tqdm(unique_labels):
        idxs = np.where(labels == label)[0]
        class_data = embeddings[idxs]

        db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
        predictions = db.fit_predict(class_data)
        noise_mask = (predictions == -1)

        c_name = class_list[label] if label < len(class_list) else str(label)
        outlier_stats[c_name] = np.sum(noise_mask)

        if np.any(noise_mask):
            real_indices = idxs[noise_mask]
            all_outliers.extend(real_indices)

    return np.array(all_outliers), outlier_stats

def apply_gcn(images):
    """
    Applies Global Contrast Normalization (GCN) to a batch of images.

    Args:
        images: Numpy array of images.
    Return:
        Numpy array of processed images.
    """
    gcn_images = []
    for img in tqdm(images):
        mean = np.mean(img)
        std = np.std(img)
        normalized = (img - mean) / (std + 1e-8)
        gcn_images.append(normalized)
    return np.array(gcn_images)

def apply_lcn(images, sigma=2.0):
    """
    Applies Local Contrast Normalization (LCN) to a batch of images.

    Args:
        images: Numpy array of images.
        sigma: Sigma for Gaussian Blur.
    Return:
        Numpy array of processed images.
    """
    lcn_images = []
    for img in tqdm(images):
        local_mean = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
        lcn_img = img - local_mean
        lcn_img = (lcn_img - np.mean(lcn_img)) / (np.std(lcn_img) + 1e-7)
        lcn_images.append(lcn_img)
    return np.array(lcn_images)

def apply_grayscale(images):
    """
    Converts RGB images to Grayscale.

    Args:
        images: Numpy array of RGB images.
    Return:
        Numpy array of grayscale images with shape (H, W, 1).
    """
    gray_images = []
    for img in tqdm(images):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = np.expand_dims(gray, axis=-1)
        gray_images.append(gray)
    return np.array(gray_images)


# --- CUSTOM CNN MODELS ---

def build_custom_cnn(input_shape, num_classes, dropout_rate=0.3, l2_strength=0.001, start_filters=32):
    """
    Builds a simple Convolutional Neural Network (CNN) from scratch.

    Args:
        input_shape: Shape of the input image (H, W, C).
        num_classes: Number of output classes.
        dropout_rate: Dropout percentage.
        l2_strength: L2 regularization factor.
        start_filters: Number of filters in the first layer.
    Return:
        A compiled Keras Sequential model (but NOT compiled with optimizer/loss yet in this function).
        (Correction: This specific function returns an uncompiled model structure, usually compiled later).
    """
    model = Sequential()
    model.add(Input(shape=input_shape))

    model.add(Conv2D(start_filters, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(dropout_rate * 0.5))

    model.add(Conv2D(start_filters * 2, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(l2_strength)))
    model.add(Conv2D(start_filters * 2, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(l2_strength)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(dropout_rate))

    model.add(Conv2D(start_filters * 4, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(dropout_rate + 0.1))

    model.add(Flatten())
    model.add(Dense(256, activation='relu', kernel_regularizer=l2(l2_strength)))
    model.add(BatchNormalization())
    model.add(Dense(num_classes, activation='softmax'))

    return model

# --- ADVANCED MODELS & TUNING (WRAPPERS) ---

def build_model_for_tuner(input_shape_clean, num_classes_clean):
    """
    Creates a wrapper function to build a Simple CNN for Keras Tuner.

    Args:
        input_shape_clean: Input shape of the images.
        num_classes_clean: Number of classes.
    Return:
        A 'builder' function that Keras Tuner calls with 'hp' (hyperparameters).
    """
    def builder(hp):
        model = Sequential()
        model.add(Input(shape=input_shape_clean))

        hp_filters = hp.Choice('start_filters', values=[32, 64])
        hp_dropout = hp.Float('dropout_rate', min_value=0.2, max_value=0.5, step=0.1)
        hp_l2 = hp.Choice('l2_strength', values=[1e-3, 1e-4, 1e-5])
        hp_learning_rate = hp.Choice('learning_rate', values=[1e-3, 1e-4])

        model.add(Conv2D(hp_filters, (3, 3), activation='relu', padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        model.add(Dropout(hp_dropout * 0.5))

        model.add(Conv2D(hp_filters * 2, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(hp_l2)))
        model.add(Conv2D(hp_filters * 2, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(hp_l2)))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        model.add(Dropout(hp_dropout))

        model.add(Conv2D(hp_filters * 4, (3, 3), activation='relu', padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        model.add(Dropout(hp_dropout + 0.1))

        model.add(Flatten())
        model.add(Dense(256, activation='relu', kernel_regularizer=l2(hp_l2)))
        model.add(BatchNormalization())
        model.add(Dense(num_classes_clean, activation='softmax'))

        f1_metric = F1Score(average='macro', name='f1_score')
        model.compile(
            optimizer=Adam(learning_rate=hp_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', f1_metric])

        return model
    return builder

def build_frozen_resnet_hyper(input_shape_clean, num_classes):
    """
    Creates a wrapper function to build a Frozen ResNet50V2 for Keras Tuner.

    Args:
        input_shape_clean: Input shape of the images.
        num_classes: Number of classes.
    Return:
        A 'builder' function that Keras Tuner calls with 'hp'.
    """
    def builder(hp):
        base_model = ResNet50V2(
            include_top=False,
            weights='imagenet',
            input_shape=input_shape_clean) 
        base_model.trainable = False

        head_model = Sequential()
        head_model.add(GlobalAveragePooling2D(input_shape=base_model.output_shape[1:]))

        head_model.add(Dense(
            units=hp.Int('dense_units_1', min_value=256, max_value=1024, step=256), 
            activation='relu'))
        head_model.add(BatchNormalization())
        head_model.add(Dropout(hp.Float('dropout_1', min_value=0.3, max_value=0.6, step=0.1))) 

        head_model.add(Dense(num_classes, activation='softmax'))

        output = head_model(base_model.output)
        model_final = Model(inputs=base_model.input, outputs=output)

        hp_learning_rate = hp.Choice('learning_rate', values=[1e-3, 5e-4, 1e-4]) 

        model_final.compile(
            optimizer=Adam(learning_rate=hp_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', F1Score(average='weighted', name='f1_score')])
        return model_final
    return builder

def build_finetune_model_clean(input_shape_clean, num_classes_clean):
    """
    Creates a wrapper to build a Fine-Tuned ResNet50V2 (unfreezing layers) for Tuner.

    Args:
        input_shape_clean: Input shape.
        num_classes_clean: Number of classes.
    Return:
        A 'builder' function that Keras Tuner calls.
    """
    def builder(hp):
        base_model = ResNet50V2(
            include_top=False,
            weights='imagenet',
            input_shape=input_shape_clean)

        unfreeze_cutoff = hp.Int('unfreeze_cutoff', min_value=140, max_value=180, step=10)

        base_model.trainable = True
        for layer in base_model.layers[:unfreeze_cutoff]:
            layer.trainable = False

        head_model = Sequential()
        head_model.add(GlobalAveragePooling2D(input_shape=base_model.output_shape[1:]))

        head_model.add(Dense(
            units=hp.Int('dense_units_1', min_value=512, max_value=1024, step=128),
            activation='relu'))
        head_model.add(BatchNormalization())
        head_model.add(Dropout(hp.Float('dropout_1', min_value=0.3, max_value=0.6, step=0.1)))

        head_model.add(Dense(num_classes_clean, activation='softmax'))

        output = head_model(base_model.output)
        model_final = Model(inputs=base_model.input, outputs=output)

        hp_learning_rate = hp.Choice('learning_rate', values=[5e-5, 1e-5, 5e-6])

        model_final.compile(
            optimizer=Adam(learning_rate=hp_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', F1Score(average='weighted', name='f1_score')])
        return model_final
    return builder

def build_bioclip_model(X_train_emb, num_classes_clean):
    """
    Creates a wrapper to build a Classification Head for BioClip embeddings.

    Args:
        X_train_emb: The training embeddings array (used to get input shape).
        num_classes_clean: Number of classes.
    Return:
        A 'builder' function that Keras Tuner calls.
    """
    def builder(hp):
        model = keras.Sequential()
        model.add(layers.Input(shape=(X_train_emb.shape[1],)))

        model.add(layers.Dense(
            units=hp.Int('units_1', min_value=256, max_value=1024, step=128),
            activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(hp.Choice('dropout_1', values=[0.3, 0.5, 0.7])))

        model.add(layers.Dense(
            units=hp.Int('units_2', min_value=128, max_value=512, step=128),
            activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(hp.Choice('dropout_2', values=[0.1, 0.3, 0.5, 0.7])))

        model.add(layers.Dense(num_classes_clean, activation='softmax'))

        f1_metric = F1Score(average='macro', name='f1_score')
        hp_lr = hp.Choice('learning_rate', values=[1e-3, 5e-4, 1e-4])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=hp_lr),
            loss='categorical_crossentropy',
            metrics=['accuracy', f1_metric])
        return model
    return builder

def build_model(X_train_emb, num_phylums, f1_metric):
    """
    Creates a wrapper to build a generic Dense model.

    Args:
        X_train_emb: Input embeddings array.
        num_phylums: Number of output classes (phylums).
        f1_metric: The metric function to use.
    Return:
        A 'builder' function that Keras Tuner calls.
    """
    def builder(hp):
        model = models.Sequential()
        model.add(layers.Input(shape=(X_train_emb.shape[1],)))

        hp_units = hp.Int('units', min_value=64, max_value=256, step=32)
        model.add(layers.Dense(units=hp_units, activation='relu'))

        model.add(layers.BatchNormalization())

        hp_dropout = hp.Float('dropout', min_value=0.2, max_value=0.5, step=0.1)
        model.add(layers.Dropout(rate=hp_dropout))

        model.add(layers.Dense(num_phylums, activation='softmax'))

        hp_lr = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])

        model.compile(optimizer=optimizers.Adam(learning_rate=hp_lr),
                      loss='categorical_crossentropy',
                      metrics=['accuracy', f1_metric])
        return model
    return builder