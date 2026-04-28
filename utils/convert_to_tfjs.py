import os
import sys
import subprocess
import argparse

def check_tensorflowjs():
    try:
        import tensorflowjs
        return True
    except ImportError:
        return False

def convert_model(keras_model_path, output_dir):
    if not check_tensorflowjs():
        print("Error: tensorflowjs not installed.")
        print("Please install it using: pip install tensorflowjs")
        return False
    
    if not os.path.exists(keras_model_path):
        print(f"Error: Keras model not found at {keras_model_path}")
        return False
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Converting {keras_model_path} to TensorFlow.js format...")
    
    try:
        import tensorflowjs as tfjs
        from tensorflow.keras.models import load_model
        
        model = load_model(keras_model_path)
        
        tfjs.converters.save_keras_model(model, output_dir)
        
        print(f"Successfully converted model to {output_dir}")
        
        model_json = os.path.join(output_dir, 'model.json')
        if os.path.exists(model_json):
            print(f"Model JSON: {model_json}")
            
            weights_files = [f for f in os.listdir(output_dir) if f.startswith('group1')]
            if weights_files:
                print(f"Weights files: {weights_files}")
        
        return True
        
    except Exception as e:
        print(f"Error during conversion: {e}")
        return False

def convert_using_command_line(keras_model_path, output_dir):
    print("Trying command line conversion...")
    
    cmd = [
        sys.executable, '-m', 'tensorflowjs.converters',
        '--input_format=keras',
        '--output_format=tfjs_layers_model',
        '--quantize_uint8=*',
        keras_model_path,
        output_dir
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("Conversion successful!")
            return True
        else:
            print(f"Conversion failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert Keras model to TensorFlow.js format')
    parser.add_argument('--model', type=str, 
                        default=os.path.join(os.path.dirname(__file__), '..', 'model', 'mnist_cnn.h5'),
                        help='Path to Keras .h5 model file')
    parser.add_argument('--output', type=str,
                        default=os.path.join(os.path.dirname(__file__), '..', 'static', 'model'),
                        help='Output directory for TensorFlow.js model')
    
    args = parser.parse_args()
    
    model_path = os.path.abspath(args.model)
    output_path = os.path.abspath(args.output)
    
    print(f"Input model: {model_path}")
    print(f"Output directory: {output_path}")
    
    success = convert_model(model_path, output_path)
    
    if not success:
        print("Trying alternative method...")
        success = convert_using_command_line(model_path, output_path)
    
    if success:
        print("\n" + "="*50)
        print("Conversion completed successfully!")
        print("="*50)
        print(f"\nTo use the model in frontend:")
        print(f"1. Make sure the output directory '{output_path}' is accessible via static files")
        print(f"2. In JavaScript, load using:")
        print(f"   const model = await tf.loadLayersModel('/static/model/model.json');")
    else:
        print("\n" + "="*50)
        print("Conversion failed!")
        print("="*50)
        print("\nPlease install tensorflowjs:")
        print("  pip install tensorflowjs")
        print("\nOr use the command line:")
        print(f"  tensorflowjs_converter --input_format=keras --output_format=tfjs_layers_model {model_path} {output_path}")
        sys.exit(1)
