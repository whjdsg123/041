from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import numpy as np
from PIL import Image
import io
import base64
import json
import os
import sys
import uuid
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from model.models import (
    MODEL_ARCHITECTURES,
    get_model_info,
    build_model,
    train_model_async,
    get_training_progress,
    load_trained_model,
    incremental_train
)

from utils.visualization import (
    generate_confusion_matrix,
    generate_accuracy_curve,
    generate_feature_maps
)

from utils.advanced_visualization import (
    generate_grad_cam_heatmap,
    get_error_samples,
    generate_error_samples_visualization,
    generate_model_comparison,
    segment_multi_digit
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
app.config['SECRET_KEY'] = 'mnist-demo-secret-key'
app.config['SESSION_TYPE'] = 'filesystem'
Session(app)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'mnist_cnn.h5')
MODELS_DIR = os.path.join(BASE_DIR, 'model')
USER_DATA_DIR = os.path.join(BASE_DIR, 'user_data')
os.makedirs(USER_DATA_DIR, exist_ok=True)

models_cache = {}
x_test_global = None
y_test_global = None
y_pred_global = None

def load_global_data():
    global x_test_global, y_test_global
    
    if x_test_global is None:
        (_, _), (x_test_global, y_test_global) = mnist.load_data()
        x_test_global = x_test_global.reshape((10000, 28, 28, 1)).astype('float32') / 255

def get_available_models():
    models = {}
    
    if os.path.exists(DEFAULT_MODEL_PATH):
        models['default'] = {
            'name': 'Default CNN',
            'path': DEFAULT_MODEL_PATH,
            'description': '预训练的基础CNN模型'
        }
    
    for model_key in os.listdir(MODELS_DIR):
        model_dir = os.path.join(MODELS_DIR, model_key)
        if os.path.isdir(model_dir):
            model_path = os.path.join(model_dir, 'model.h5')
            model_info_path = os.path.join(model_dir, 'model_info.json')
            
            if os.path.exists(model_path):
                info = {'name': model_key, 'path': model_path}
                if os.path.exists(model_info_path):
                    with open(model_info_path, 'r') as f:
                        info.update(json.load(f))
                models[model_key] = info
    
    return models

def load_model_from_cache(model_key='default'):
    global models_cache
    
    if model_key in models_cache:
        return models_cache[model_key]
    
    available = get_available_models()
    if model_key in available:
        model = load_model(available[model_key]['path'])
        models_cache[model_key] = model
        return model
    
    if 'default' in available:
        model = load_model(available['default']['path'])
        models_cache['default'] = model
        return model
    
    return None

def preprocess_image(image_data):
    if image_data.startswith('data:image'):
        image_data = image_data.split(',')[1]
    
    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes)).convert('L')
    
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    
    img_array = np.array(image).astype('float32')
    img_array = 255 - img_array
    
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array, np.array(image)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/models', methods=['GET'])
def list_models():
    models = get_available_models()
    architectures = get_model_info()
    return jsonify({
        'available_models': models,
        'architectures': architectures
    })

@app.route('/api/model_status', methods=['GET'])
def model_status():
    model_key = request.args.get('model', 'default')
    model = load_model_from_cache(model_key)
    
    available = get_available_models()
    model_info = available.get(model_key, {})
    
    return jsonify({
        'model_loaded': model is not None,
        'model_key': model_key,
        'model_info': model_info,
        'available_models': available
    })

@app.route('/api/train', methods=['POST'])
def start_training():
    data = request.get_json() or {}
    
    model_key = data.get('model_key', f'trained_{uuid.uuid4().hex[:8]}')
    architecture = data.get('architecture', 'simple_cnn')
    epochs = data.get('epochs')
    dataset = data.get('dataset', 'mnist')
    batch_size = data.get('batch_size', 128)
    validation_split = data.get('validation_split', 0.1)
    
    if architecture not in MODEL_ARCHITECTURES:
        return jsonify({'error': f'Unknown architecture: {architecture}'}), 400
    
    result = train_model_async(
        model_key=model_key,
        architecture=architecture,
        epochs=epochs,
        dataset=dataset,
        batch_size=batch_size,
        validation_split=validation_split
    )
    
    return jsonify(result)

@app.route('/api/train/progress', methods=['GET'])
def training_progress():
    model_key = request.args.get('model_key')
    if not model_key:
        return jsonify({'error': 'model_key required'}), 400
    
    progress = get_training_progress(model_key)
    return jsonify(progress)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        model_key = data.get('model', 'default')
        model = load_model_from_cache(model_key)
        
        if model is None:
            return jsonify({'error': 'Model not found. Please train or load a model first.'}), 500
        
        img_array, original_img = preprocess_image(data['image'])
        
        prediction = model.predict(img_array, verbose=0)
        predicted_digit = int(np.argmax(prediction[0]))
        confidence = float(prediction[0][predicted_digit])
        
        all_probabilities = [float(p) for p in prediction[0]]
        
        return jsonify({
            'digit': predicted_digit,
            'confidence': confidence,
            'probabilities': all_probabilities,
            'model_used': model_key
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/multi', methods=['POST'])
def predict_multi_digit():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        model_key = data.get('model', 'default')
        model = load_model_from_cache(model_key)
        
        if model is None:
            return jsonify({'error': 'Model not found'}), 500
        
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        img_array = np.array(image).astype('float32')
        img_array = 255 - img_array
        
        segments, bounds = segment_multi_digit(img_array)
        
        if not segments:
            return jsonify({
                'digits': [],
                'combined': '',
                'message': 'No digits detected'
            })
        
        predictions = []
        processed_segments = []
        
        for seg in segments:
            seg_img = Image.fromarray(seg.astype('uint8'))
            
            target_size = 28
            h, w = seg_img.size if seg_img.mode else (seg.shape[1], seg.shape[0])
            max_dim = max(seg.shape)
            scale = target_size / max_dim * 0.8
            
            new_w = int(seg.shape[1] * scale)
            new_h = int(seg.shape[0] * scale)
            
            seg_img = seg_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            canvas = Image.new('L', (28, 28), 0)
            paste_x = (28 - new_w) // 2
            paste_y = (28 - new_h) // 2
            canvas.paste(seg_img, (paste_x, paste_y))
            
            processed = np.array(canvas).astype('float32') / 255.0
            processed = processed.reshape(1, 28, 28, 1)
            processed_segments.append(processed)
            
            pred = model.predict(processed, verbose=0)
            digit = int(np.argmax(pred[0]))
            confidence = float(pred[0][digit])
            
            predictions.append({
                'digit': digit,
                'confidence': confidence,
                'probabilities': [float(p) for p in pred[0]]
            })
        
        combined = ''.join([str(p['digit']) for p in predictions])
        
        return jsonify({
            'digits': predictions,
            'combined': combined,
            'num_digits': len(predictions)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    try:
        data = request.get_json()
        if not data or 'images' not in data:
            return jsonify({'error': 'No images provided'}), 400
        
        model_key = data.get('model', 'default')
        model = load_model_from_cache(model_key)
        
        if model is None:
            return jsonify({'error': 'Model not found'}), 500
        
        images = data['images']
        batch_results = []
        
        for img_data in images:
            try:
                img_array, _ = preprocess_image(img_data)
                prediction = model.predict(img_array, verbose=0)
                digit = int(np.argmax(prediction[0]))
                confidence = float(prediction[0][digit])
                
                batch_results.append({
                    'success': True,
                    'digit': digit,
                    'confidence': confidence,
                    'probabilities': [float(p) for p in prediction[0]]
                })
            except Exception as e:
                batch_results.append({
                    'success': False,
                    'error': str(e)
                })
        
        return jsonify({
            'results': batch_results,
            'total': len(batch_results),
            'successful': sum(1 for r in batch_results if r.get('success'))
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feature_maps', methods=['POST'])
def get_feature_maps_api():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        model_key = data.get('model', 'default')
        model = load_model_from_cache(model_key)
        
        if model is None:
            return jsonify({'error': 'Model not found'}), 500
        
        img_array, _ = preprocess_image(data['image'])
        
        feature_maps = generate_feature_maps(model, img_array)
        
        return jsonify({
            'feature_maps': feature_maps,
            'model_used': model_key
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/gradcam', methods=['POST'])
def get_gradcam():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        model_key = data.get('model', 'default')
        layer_name = data.get('layer_name')
        class_idx = data.get('class_idx')
        
        model = load_model_from_cache(model_key)
        if model is None:
            return jsonify({'error': 'Model not found'}), 500
        
        img_array, original_img = preprocess_image(data['image'])
        
        if class_idx is not None:
            class_idx = int(class_idx)
        
        result = generate_grad_cam_heatmap(model, img_array, original_img.reshape(28, 28))
        
        if result is None:
            return jsonify({'error': 'Failed to generate Grad-CAM'}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/confusion_matrix', methods=['GET'])
def get_confusion_matrix_api():
    try:
        global y_pred_global
        
        load_global_data()
        model_key = request.args.get('model', 'default')
        model = load_model_from_cache(model_key)
        
        if model is None:
            return jsonify({'error': 'Model not found'}), 500
        
        if y_pred_global is None:
            y_pred_proba = model.predict(x_test_global, verbose=0)
            y_pred_global = np.argmax(y_pred_proba, axis=1)
        
        y_true = np.argmax(to_categorical(mnist.load_data()[1][1], 10), axis=1)
        
        confusion_matrix_data = generate_confusion_matrix(y_true, y_pred_global)
        
        return jsonify({
            'confusion_matrix': confusion_matrix_data
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/accuracy_curve', methods=['GET'])
def get_accuracy_curve_api():
    try:
        model_key = request.args.get('model', 'default')
        
        history_path = os.path.join(MODELS_DIR, model_key, 'training_history.json')
        if not os.path.exists(history_path):
            default_history = os.path.join(MODELS_DIR, 'training_history.json')
            if os.path.exists(default_history):
                history_path = default_history
            else:
                return jsonify({'error': 'Training history not available'}), 500
        
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        accuracy_curve_data = generate_accuracy_curve(history)
        
        return jsonify({
            'accuracy_curve': accuracy_curve_data
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/error_samples', methods=['GET'])
def get_error_samples_api():
    try:
        load_global_data()
        model_key = request.args.get('model', 'default')
        num_samples = int(request.args.get('num', 20))
        
        model = load_model_from_cache(model_key)
        if model is None:
            return jsonify({'error': 'Model not found'}), 500
        
        y_test_cat = to_categorical(mnist.load_data()[1][1], 10)
        
        error_samples = get_error_samples(model, x_test_global, y_test_cat, num_samples)
        
        if not error_samples:
            return jsonify({
                'message': 'No error samples found - perfect accuracy!',
                'samples': []
            })
        
        visualization = generate_error_samples_visualization(error_samples)
        
        return jsonify({
            'samples': error_samples,
            'visualization': visualization['image'] if visualization else None,
            'count': len(error_samples)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/correct', methods=['POST'])
def correct_prediction():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        image = data.get('image')
        correct_label = data.get('correct_label')
        predicted_label = data.get('predicted_label')
        
        if image is None or correct_label is None:
            return jsonify({'error': 'Image and correct_label required'}), 400
        
        user_id = session.get('user_id', str(uuid.uuid4()))
        session['user_id'] = user_id
        
        user_dir = os.path.join(USER_DATA_DIR, user_id)
        os.makedirs(user_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        correction_id = f'correction_{timestamp}'
        
        img_array, _ = preprocess_image(image)
        
        correction_data = {
            'id': correction_id,
            'timestamp': timestamp,
            'correct_label': int(correct_label),
            'predicted_label': int(predicted_label) if predicted_label is not None else None,
            'image': img_array[0].tolist()
        }
        
        corrections_file = os.path.join(user_dir, 'corrections.json')
        corrections = []
        if os.path.exists(corrections_file):
            with open(corrections_file, 'r') as f:
                corrections = json.load(f)
        
        corrections.append(correction_data)
        with open(corrections_file, 'w') as f:
            json.dump(corrections, f)
        
        return jsonify({
            'status': 'saved',
            'correction_id': correction_id,
            'total_corrections': len(corrections)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/incremental_train', methods=['POST'])
def incremental_train_api():
    try:
        data = request.get_json() or {}
        
        model_key = data.get('model', 'default')
        epochs = data.get('epochs', 5)
        batch_size = data.get('batch_size', 32)
        
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({'error': 'No user corrections found'}), 400
        
        corrections_file = os.path.join(USER_DATA_DIR, user_id, 'corrections.json')
        if not os.path.exists(corrections_file):
            return jsonify({'error': 'No corrections found'}), 400
        
        with open(corrections_file, 'r') as f:
            corrections = json.load(f)
        
        if not corrections:
            return jsonify({'error': 'No corrections available'}), 400
        
        new_data = []
        new_labels = []
        
        for corr in corrections:
            new_data.append(corr['image'])
            new_labels.append(corr['correct_label'])
        
        result = incremental_train(
            model_key=model_key,
            new_data=new_data,
            new_labels=new_labels,
            epochs=epochs,
            batch_size=batch_size
        )
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/user/corrections', methods=['GET'])
def get_user_corrections():
    try:
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({'corrections': [], 'count': 0})
        
        corrections_file = os.path.join(USER_DATA_DIR, user_id, 'corrections.json')
        if not os.path.exists(corrections_file):
            return jsonify({'corrections': [], 'count': 0})
        
        with open(corrections_file, 'r') as f:
            corrections = json.load(f)
        
        return jsonify({
            'corrections': [{'id': c['id'], 'correct_label': c['correct_label'], 
                           'predicted_label': c['predicted_label']} for c in corrections],
            'count': len(corrections)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear_cache', methods=['POST'])
def clear_cache():
    global models_cache, y_pred_global
    models_cache = {}
    y_pred_global = None
    return jsonify({'status': 'cache_cleared'})

if __name__ == '__main__':
    load_global_data()
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
