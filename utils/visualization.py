import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Model
import base64
import io

def generate_confusion_matrix(y_true, y_pred, normalize=True):
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm = np.around(cm, decimals=2)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f' if normalize else 'd',
                xticklabels=[str(i) for i in range(10)],
                yticklabels=[str(i) for i in range(10)])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return {
        'image': image_base64,
        'matrix': cm.tolist(),
        'normalize': normalize
    }

def generate_accuracy_curve(history):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Training Accuracy', marker='o', linewidth=2)
    plt.plot(history['val_accuracy'], label='Validation Accuracy', marker='s', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Training Loss', marker='o', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', marker='s', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Model Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return {
        'image': image_base64,
        'train_accuracy': history['accuracy'],
        'val_accuracy': history['val_accuracy'],
        'train_loss': history['loss'],
        'val_loss': history['val_loss']
    }

def generate_feature_maps(model, img_array, layer_indices=None):
    layer_outputs = []
    layer_names = []
    
    for i, layer in enumerate(model.layers):
        if 'conv2d' in layer.name.lower() or 'max_pooling2d' in layer.name.lower():
            layer_outputs.append(layer.output)
            layer_names.append(layer.name)
    
    if layer_indices is not None:
        layer_outputs = [layer_outputs[i] for i in layer_indices if i < len(layer_outputs)]
        layer_names = [layer_names[i] for i in layer_indices if i < len(layer_names)]
    
    feature_map_model = Model(inputs=model.inputs, outputs=layer_outputs)
    feature_maps = feature_map_model.predict(img_array, verbose=0)
    
    result = []
    
    for i, (layer_name, fm) in enumerate(zip(layer_names, feature_maps)):
        num_filters = fm.shape[-1]
        size = int(np.ceil(np.sqrt(num_filters)))
        
        fig, axes = plt.subplots(size, size, figsize=(12, 12))
        fig.suptitle(f'Layer: {layer_name} ({num_filters} filters)', fontsize=14, y=0.98)
        
        for j in range(size * size):
            row = j // size
            col = j % size
            ax = axes[row, col] if size > 1 else axes
            
            if j < num_filters:
                fm_img = fm[0, :, :, j]
                ax.imshow(fm_img, cmap='viridis', aspect='auto')
                ax.set_title(f'Filter {j+1}', fontsize=8)
            ax.axis('off')
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100)
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()
        
        result.append({
            'layer_name': layer_name,
            'num_filters': num_filters,
            'image': image_base64
        })
    
    return result

def generate_sample_images(x_test, y_test, num_samples=10):
    indices = np.random.choice(len(x_test), num_samples, replace=False)
    
    result = []
    for idx in indices:
        img = x_test[idx].reshape(28, 28)
        label = np.argmax(y_test[idx]) if len(y_test[idx].shape) > 0 else y_test[idx]
        
        plt.figure(figsize=(2, 2))
        plt.imshow(img, cmap='gray')
        plt.title(f'Label: {label}')
        plt.axis('off')
        
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100)
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()
        
        result.append({
            'label': int(label),
            'image': image_base64
        })
    
    return result
