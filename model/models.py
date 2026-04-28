import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist, emnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import Callback
import numpy as np
import os
import json
import threading

class TrainingProgressCallback(Callback):
    def __init__(self, progress_tracker):
        super().__init__()
        self.progress_tracker = progress_tracker
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.progress_tracker.update_epoch(
            epoch + 1,
            logs.get('accuracy', 0),
            logs.get('val_accuracy', 0),
            logs.get('loss', 0),
            logs.get('val_loss', 0)
        )
    
    def on_batch_end(self, batch, logs=None):
        logs = logs or {}
        self.progress_tracker.update_batch(batch, logs.get('loss', 0))

class ProgressTracker:
    def __init__(self, total_epochs, steps_per_epoch):
        self.total_epochs = total_epochs
        self.steps_per_epoch = steps_per_epoch
        self.current_epoch = 0
        self.current_batch = 0
        self.history = {
            'accuracy': [],
            'val_accuracy': [],
            'loss': [],
            'val_loss': []
        }
        self.is_training = False
        self.error = None
    
    def update_epoch(self, epoch, accuracy, val_accuracy, loss, val_loss):
        self.current_epoch = epoch
        self.history['accuracy'].append(float(accuracy))
        self.history['val_accuracy'].append(float(val_accuracy))
        self.history['loss'].append(float(loss))
        self.history['val_loss'].append(float(val_loss))
    
    def update_batch(self, batch, loss):
        self.current_batch = batch
    
    def get_progress(self):
        if self.total_epochs == 0:
            return {'progress': 0}
        epoch_progress = (self.current_epoch - 1) / self.total_epochs if self.current_epoch > 0 else 0
        batch_progress = (self.current_batch / self.steps_per_epoch) / self.total_epochs if self.steps_per_epoch > 0 else 0
        total_progress = (epoch_progress + batch_progress) * 100
        return {
            'is_training': self.is_training,
            'current_epoch': self.current_epoch,
            'total_epochs': self.total_epochs,
            'current_batch': self.current_batch,
            'steps_per_epoch': self.steps_per_epoch,
            'progress': min(total_progress, 100),
            'history': self.history,
            'error': self.error
        }

def prepare_data(dataset='mnist'):
    if dataset == 'emnist':
        (x_train, y_train), (x_test, y_test) = emnist.load_data('digits')
    else:
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    x_train = x_train.reshape((x_train.shape[0], 28, 28, 1)).astype('float32') / 255
    x_test = x_test.reshape((x_test.shape[0], 28, 28, 1)).astype('float32') / 255
    
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    return (x_train, y_train), (x_test, y_test)

def build_simple_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ], name='SimpleCNN')
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_lenet():
    model = models.Sequential([
        layers.Conv2D(6, (5, 5), activation='relu', input_shape=(28, 28, 1), padding='same'),
        layers.AveragePooling2D((2, 2)),
        layers.Conv2D(16, (5, 5), activation='relu'),
        layers.AveragePooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(120, activation='relu'),
        layers.Dense(84, activation='relu'),
        layers.Dense(10, activation='softmax')
    ], name='LeNet-5')
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_deep_cnn():
    model = models.Sequential([
        layers.Conv2D(64, (3, 3), activation='relu', input_shape=(28, 28, 1), padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ], name='DeepCNN')
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_residual_block(filters, kernel_size=3, stride=1):
    def block(input_tensor):
        x = layers.Conv2D(filters, kernel_size, padding='same', strides=stride)(input_tensor)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        x = layers.Conv2D(filters, kernel_size, padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        if stride != 1 or input_tensor.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=stride)(input_tensor)
            shortcut = layers.BatchNormalization()(shortcut)
        else:
            shortcut = input_tensor
        
        x = layers.Add()([x, shortcut])
        x = layers.Activation('relu')(x)
        return x
    return block

def build_resnet():
    inputs = layers.Input(shape=(28, 28, 1))
    
    x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = build_residual_block(32)(x)
    x = build_residual_block(64, stride=2)(x)
    x = build_residual_block(64)(x)
    x = build_residual_block(128, stride=2)(x)
    x = build_residual_block(128)(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(10, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name='MiniResNet')
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

MODEL_ARCHITECTURES = {
    'simple_cnn': {
        'name': 'SimpleCNN',
        'description': '基础CNN，3层卷积，适合快速训练和教学演示',
        'builder': build_simple_cnn,
        'default_epochs': 10
    },
    'lenet': {
        'name': 'LeNet-5',
        'description': '经典LeNet-5架构，平均池化，适合理解CNN基础',
        'builder': build_lenet,
        'default_epochs': 12
    },
    'deep_cnn': {
        'name': 'DeepCNN',
        'description': '深度CNN，包含BatchNorm和Dropout，准确率更高',
        'builder': build_deep_cnn,
        'default_epochs': 15
    },
    'resnet': {
        'name': 'MiniResNet',
        'description': '残差网络，包含跳跃连接，适合理解深度学习高级概念',
        'builder': build_resnet,
        'default_epochs': 15
    }
}

def get_model_info():
    info = {}
    for key, value in MODEL_ARCHITECTURES.items():
        info[key] = {
            'name': value['name'],
            'description': value['description'],
            'default_epochs': value['default_epochs']
        }
    return info

def build_model(architecture='simple_cnn'):
    if architecture not in MODEL_ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")
    return MODEL_ARCHITECTURES[architecture]['builder']()

progress_trackers = {}
training_threads = {}

def train_model_async(model_key, architecture='simple_cnn', epochs=None, dataset='mnist', 
                       batch_size=128, validation_split=0.1):
    global progress_trackers, training_threads
    
    if model_key in progress_trackers and progress_trackers[model_key].is_training:
        return {'error': 'Training already in progress'}
    
    if epochs is None:
        epochs = MODEL_ARCHITECTURES[architecture]['default_epochs']
    
    steps_per_epoch = int((60000 * (1 - validation_split)) / batch_size)
    progress_tracker = ProgressTracker(epochs, steps_per_epoch)
    progress_tracker.is_training = True
    progress_trackers[model_key] = progress_tracker
    
    def training_task():
        try:
            (x_train, y_train), (x_test, y_test) = prepare_data(dataset)
            
            model = build_model(architecture)
            
            history = model.fit(
                x_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                callbacks=[TrainingProgressCallback(progress_tracker)],
                verbose=0
            )
            
            test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
            
            model_dir = os.path.join(os.path.dirname(__file__), model_key)
            os.makedirs(model_dir, exist_ok=True)
            
            model_path = os.path.join(model_dir, 'model.h5')
            model.save(model_path)
            
            history_path = os.path.join(model_dir, 'training_history.json')
            with open(history_path, 'w') as f:
                json.dump({
                    'accuracy': [float(x) for x in history.history['accuracy']],
                    'val_accuracy': [float(x) for x in history.history['val_accuracy']],
                    'loss': [float(x) for x in history.history['loss']],
                    'val_loss': [float(x) for x in history.history['val_loss']],
                    'test_accuracy': float(test_acc),
                    'test_loss': float(test_loss)
                }, f)
            
            model_info_path = os.path.join(model_dir, 'model_info.json')
            with open(model_info_path, 'w') as f:
                json.dump({
                    'architecture': architecture,
                    'name': MODEL_ARCHITECTURES[architecture]['name'],
                    'epochs': epochs,
                    'batch_size': batch_size,
                    'dataset': dataset,
                    'test_accuracy': float(test_acc),
                    'test_loss': float(test_loss)
                }, f)
            
            progress_tracker.is_training = False
            
        except Exception as e:
            progress_tracker.is_training = False
            progress_tracker.error = str(e)
    
    thread = threading.Thread(target=training_task)
    thread.daemon = True
    thread.start()
    training_threads[model_key] = thread
    
    return {'status': 'training_started', 'model_key': model_key}

def get_training_progress(model_key):
    if model_key not in progress_trackers:
        return {'error': 'No training session found'}
    return progress_trackers[model_key].get_progress()

def load_trained_model(model_key='default'):
    model_path = os.path.join(os.path.dirname(__file__), model_key, 'model.h5')
    if not os.path.exists(model_path):
        default_path = os.path.join(os.path.dirname(__file__), 'mnist_cnn.h5')
        if os.path.exists(default_path):
            return load_model(default_path)
        return None
    return load_model(model_path)

def incremental_train(model_key, new_data, new_labels, epochs=5, batch_size=32):
    model = load_trained_model(model_key)
    if model is None:
        return {'error': 'Model not found'}
    
    new_data = np.array(new_data).reshape(-1, 28, 28, 1).astype('float32') / 255
    new_labels = to_categorical(np.array(new_labels), 10)
    
    history = model.fit(
        new_data, new_labels,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )
    
    model_dir = os.path.join(os.path.dirname(__file__), model_key)
    model_path = os.path.join(model_dir, 'model.h5')
    model.save(model_path)
    
    return {
        'status': 'success',
        'history': {
            'accuracy': [float(x) for x in history.history['accuracy']],
            'loss': [float(x) for x in history.history['loss']]
        }
    }
