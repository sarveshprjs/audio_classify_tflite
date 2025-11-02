from flask_cors import CORS
from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
import librosa

app = Flask(__name__)
CORS(app)

# Load model
MODEL_PATH = "yamnet.tflite"
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict_audio(file_path):
    y, sr = librosa.load(file_path, sr=16000, mono=True)
    y = y.astype(np.float32)

    # Match model input length
    expected_len = input_details[0]['shape'][0]
    if len(y) < expected_len:
        y = np.pad(y, (0, expected_len - len(y)))
    else:
        y = y[:expected_len]

    # Add batch dim if needed
    if len(input_details[0]['shape']) > 1:
        y = np.expand_dims(y, axis=0)

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], y)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    # ✅ Get top 3 predictions
    top_indices = np.argsort(output_data)[-3:][::-1]  # top 3
    top_scores = output_data[top_indices]

    # ✅ Load YAMNet class labels
    with open("yamnet_class_map.csv", "r") as f:
        labels = [line.strip() for line in f.readlines()][1:]  # skip header

    results = []
    for i, idx in enumerate(top_indices):
        results.append({
            "rank": i + 1,
            "class_name": labels[idx],
            "confidence": float(top_scores[i])
        })

    return results


@app.route("/predict", methods=["POST"])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'})
    file = request.files['audio']
    file_path = "temp.wav"
    file.save(file_path)

    predictions = predict_audio(file_path)
    return jsonify(predictions)

if __name__ == "__main__":
    app.run(debug=True)
