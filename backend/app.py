from flask import Flask, render_template, request, jsonify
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

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils.visualization import (
    generate_confusion_matrix,
    generate_accuracy_curve,
    generate_feature_maps
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'mnist_cnn.h5')
HISTORY_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'training_history.json')

model = None
x_test = None
y_test = None
y_pred = None

def load_resources():
    global model, x_test, y_test, y_pred
    
    if model is None and os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
    
    if x_test is None:
        (_, _), (x_test, y_test) = mnist.load_data()
        x_test = x_test.reshape((10000, 28, 28, 1)).astype('float32') / 255
    
    if y_pred is None and model is not None:
        y_pred_proba = model.predict(x_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        img_array = np.array(image).astype('float32')
        img_array = 255 - img_array
        
        img_array = img_array / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        load_resources()
        if model is None:
            return jsonify({'error': 'Model not trained yet. Please train the model first.'}), 500
        
        prediction = model.predict(img_array, verbose=0)
        predicted_digit = int(np.argmax(prediction[0]))
        confidence = float(prediction[0][predicted_digit])
        
        all_probabilities = [float(p) for p in prediction[0]]
        
        return jsonify({
            'digit': predicted_digit,
            'confidence': confidence,
            'probabilities': all_probabilities
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/feature_maps', methods=['POST'])
def get_feature_maps():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        img_array = np.array(image).astype('float32')
        img_array = 255 - img_array
        img_array = img_array / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        load_resources()
        if model is None:
            return jsonify({'error': 'Model not trained yet'}), 500
        
        feature_maps = generate_feature_maps(model, img_array)
        
        return jsonify({
            'feature_maps': feature_maps
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/confusion_matrix', methods=['GET'])
def get_confusion_matrix():
    try:
        load_resources()
        if y_test is None or y_pred is None:
            return jsonify({'error': 'Test data not available'}), 500
        
        confusion_matrix_data = generate_confusion_matrix(y_test, y_pred)
        
        return jsonify({
            'confusion_matrix': confusion_matrix_data
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/accuracy_curve', methods=['GET'])
def get_accuracy_curve():
    try:
        if not os.path.exists(HISTORY_PATH):
            return jsonify({'error': 'Training history not available'}), 500
        
        with open(HISTORY_PATH, 'r') as f:
            history = json.load(f)
        
        accuracy_curve_data = generate_accuracy_curve(history)
        
        return jsonify({
            'accuracy_curve': accuracy_curve_data
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_status', methods=['GET'])
def model_status():
    load_resources()
    status = {
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'test_data_available': x_test is not None
    }
    return jsonify(status)

if __name__ == '__main__':
    load_resources()
    app.run(debug=True, host='0.0.0.0', port=5000)
