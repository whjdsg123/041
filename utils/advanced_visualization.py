import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.datasets import mnist
from tensorflow.keras import backend as K
import tensorflow as tf
import base64
import io
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils.visualization import generate_confusion_matrix, generate_accuracy_curve

def grad_cam(model, img_array, layer_name=None, class_idx=None):
    if layer_name is None:
        for layer in reversed(model.layers):
            if 'conv2d' in layer.name.lower():
                layer_name = layer.name
                break
    
    if layer_name is None:
        return None, None
    
    grad_model = Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if class_idx is None:
            class_idx = np.argmax(predictions[0])
        loss = predictions[:, class_idx]
    
    output = conv_outputs[0]
    grads = tape.gradient(loss, conv_outputs)[0]
    
    guided_grads = tf.cast(output > 0, 'float32') * tf.cast(grads > 0, 'float32') * grads
    
    weights = tf.reduce_mean(guided_grads, axis=(0, 1))
    cam = np.ones(output.shape[0:2], dtype=np.float32)
    
    for i, w in enumerate(weights):
        cam += w * output[:, :, i]
    
    cam = np.maximum(cam, 0)
    cam = cam / (np.max(cam) + 1e-8)
    
    return cam, class_idx

def generate_grad_cam_heatmap(model, img_array, original_image=None):
    cam, class_idx = grad_cam(model, img_array)
    
    if cam is None:
        return None
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    if original_image is not None:
        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
    
    axes[1].imshow(cam, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    if original_image is not None:
        cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(
            original_image.shape, Image.Resampling.LANCZOS))
        axes[2].imshow(original_image, cmap='gray')
        axes[2].imshow(cam_resized, cmap='jet', alpha=0.5, vmin=0, vmax=255)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
    else:
        axes[2].imshow(cam, cmap='jet', interpolation='bilinear')
        axes[2].set_title('Smooth Heatmap')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return {
        'image': image_base64,
        'predicted_class': int(class_idx),
        'heatmap': cam.tolist()
    }

def get_error_samples(model, x_test, y_test, num_samples=20):
    y_pred_proba = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_test, axis=1) if len(y_test.shape) > 1 else y_test
    
    error_indices = np.where(y_pred != y_true)[0]
    
    if len(error_indices) == 0:
        return []
    
    if len(error_indices) < num_samples:
        selected_indices = error_indices
    else:
        selected_indices = np.random.choice(error_indices, num_samples, replace=False)
    
    error_samples = []
    for idx in selected_indices:
        error_samples.append({
            'index': int(idx),
            'true_label': int(y_true[idx]),
            'predicted_label': int(y_pred[idx]),
            'confidence': float(y_pred_proba[idx][y_pred[idx]]),
            'image': x_test[idx].reshape(28, 28).tolist()
        })
    
    return error_samples

def generate_error_samples_visualization(error_samples, cols=5):
    if not error_samples:
        return None
    
    n = len(error_samples)
    rows = int(np.ceil(n / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.5))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, sample in enumerate(error_samples):
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        
        img = np.array(sample['image'])
        ax.imshow(img, cmap='gray')
        
        true_label = sample['true_label']
        pred_label = sample['predicted_label']
        confidence = sample['confidence']
        
        title_color = 'red' if true_label != pred_label else 'green'
        ax.set_title(
            f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}',
            color=title_color,
            fontsize=10
        )
        ax.axis('off')
    
    for i in range(n, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.suptitle('Misclassified Samples (Error Analysis)', fontsize=16, y=1.02)
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return {
        'image': image_base64,
        'samples': error_samples
    }

def generate_model_comparison(model_names, model_histories):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))
    
    for i, (name, history) in enumerate(zip(model_names, model_histories)):
        color = colors[i]
        axes[0].plot(history['accuracy'], label=f'{name} (Train)', 
                     color=color, linestyle='-', marker='o', markersize=4)
        axes[0].plot(history['val_accuracy'], label=f'{name} (Val)', 
                     color=color, linestyle='--', marker='s', markersize=4)
        
        axes[1].plot(history['loss'], label=f'{name} (Train)', 
                     color=color, linestyle='-', marker='o', markersize=4)
        axes[1].plot(history['val_loss'], label=f'{name} (Val)', 
                     color=color, linestyle='--', marker='s', markersize=4)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy Comparison')
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Model Loss Comparison')
    axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return {
        'image': image_base64
    }

def generate_multi_digit_visualization(segments, predictions):
    n = len(segments)
    if n == 0:
        return None
    
    fig, axes = plt.subplots(1, n, figsize=(n * 3, 3.5))
    if n == 1:
        axes = [axes]
    
    for i, (segment, pred) in enumerate(zip(segments, predictions)):
        ax = axes[i]
        ax.imshow(segment, cmap='gray')
        ax.set_title(f'Digit: {pred["digit"]}\nConf: {pred["confidence"]:.2f}', fontsize=10)
        ax.axis('off')
    
    plt.suptitle('Multi-Digit Recognition Result', fontsize=14, y=1.02)
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return {
        'image': image_base64
    }

try:
    from PIL import Image
except ImportError:
    pass

def segment_multi_digit(image_array, min_width=10):
    if len(image_array.shape) == 3:
        if image_array.shape[2] == 1:
            gray = image_array[:, :, 0]
        else:
            gray = np.mean(image_array[:, :, :3], axis=2)
    else:
        gray = image_array
    
    h, w = gray.shape
    col_sums = np.sum(gray, axis=0)
    
    threshold = np.max(col_sums) * 0.05
    in_digit = False
    segments = []
    start_col = 0
    
    for col in range(w):
        if col_sums[col] > threshold:
            if not in_digit:
                in_digit = True
                start_col = col
        else:
            if in_digit:
                in_digit = False
                if col - start_col >= min_width:
                    segments.append((start_col, col))
    
    if in_digit and w - start_col >= min_width:
        segments.append((start_col, w))
    
    digit_images = []
    for start, end in segments:
        digit_img = gray[:, start:end]
        
        row_sums = np.sum(digit_img, axis=1)
        row_threshold = np.max(row_sums) * 0.05
        
        in_row = False
        start_row = 0
        end_row = h
        
        for row in range(h):
            if row_sums[row] > row_threshold:
                if not in_row:
                    in_row = True
                    start_row = row
                end_row = row + 1
        
        if end_row - start_row > 5:
            digit_img = digit_img[start_row:end_row, :]
        
        digit_images.append(digit_img)
    
    return digit_images, segments
