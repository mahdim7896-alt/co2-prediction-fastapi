import os
import joblib
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

class CO2Predictor:
    def __init__(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))  #app
        self.project_root = os.path.dirname(current_dir)  #co2_fastapi_app



        self.model_path = os.path.join(self.project_root, 'co2_model.keras')
        self.scaler_x_path = os.path.join(self.project_root, 'scaler_x.pkl')
        self.scaler_y_path = os.path.join(self.project_root, 'scaler_y.pkl')

        print("loading...")
        self.model = self.load_model()
        self.scaler_x = self.load_scaler(self.scaler_x_path)
        self.scaler_y = self.load_scaler(self.scaler_y_path)
        print("model loaded")

    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        return tf.keras.models.load_model(self.model_path)
    
    def load_scaler(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Scaler not found: {path}")
        return joblib.load(path)

    def predict_co2(self, features):
        if len(features) != 3:
            raise ValueError(f"Expected 3 features, got {len(features)}")

        input_data = np.array(features).reshape(1, -1)
        scaled_input = self.scaler_x.transform(input_data)
        scaled_prediction = self.model.predict(scaled_input, verbose=0)
        prediction = self.scaler_y.inverse_transform(scaled_prediction)
        return float(prediction[0][0])

from predictor import CO2Predictor

predictor = CO2Predictor()
print(predictor.predict_co2([2.0, 4, 8.5]))   