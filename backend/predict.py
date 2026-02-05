# predict.py
# Load trained model and make predictions on new samples

import numpy as np
import joblib
from tensorflow import keras

# Load artifacts
model = keras.models.load_model("tmp/best_model.keras")
scaler = joblib.load("tmp/scaler.pkl")

def predict_diagnosis(input_data):
    """
    input_data: list or array of 30 feature values
    returns: 0 (malignant) or 1 (benign)
    """
    input_array = np.asarray(input_data).reshape(1, -1)
    input_std = scaler.transform(input_array)
    prediction = model.predict(input_std, verbose=0)
    return int(np.argmax(prediction, axis=1)[0])

if __name__ == "__main__":
    # Example usage
    example_sample = [
        17.99, 10.38, 122.80, 1001.0, 0.1184, 0.2776,
        0.3001, 0.1471, 0.2419, 0.07871,
        1.095, 0.9053, 8.589, 153.4, 0.006399,
        0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
        25.38, 17.33, 184.6, 2019.0, 0.1622,
        0.6656, 0.7119, 0.2654, 0.4601, 0.1189
    ]

    pred = predict_diagnosis(example_sample)
    print("Prediction:", "Benign" if pred == 1 else "Malignant")
