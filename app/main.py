import os
import sys

# بدست آوردن مسیر پوشه app و ریشه پروژه
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

# اضافه کردن مسیر ریشه پروژه و پوشه app به مسیرهای پایتون
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predictor import CO2Predictor
import uvicorn

app = FastAPI(
    title="CO2 Emission Predictor API",
    description="این API میزان آلایندگی خودرو را بر اساس مشخصات فنی پیش‌بینی می‌کند.",
    version="1.0.0"
)
try:
    predictor = CO2Predictor()
except Exception as e:
    print(f"Error loading model: {e}")
    predictor = None

class VehicleFeatures(BaseModel):
    engine_size: float   
    cylinders: float      
    fuel_consumption: float

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "سرویس پیش‌بینی CO2 فعال است. برای استفاده از رابط کاربری به مسیر /docs بروید."
    }

@app.post("/predict")
def predict_co2(data: VehicleFeatures):
    if predictor is None:
        raise HTTPException(
            status_code=500, 
            detail="مدل هوش مصنوعی به درستی بارگذاری نشده است.")

    try:
        # تبدیل ورودی‌ها به لیست مرتب جهت ارسال به مدل
        input_data = [data.engine_size, data.cylinders, data.fuel_consumption]
        
        # انجام پیش‌بینی
        prediction = predictor.predict_co2(input_data)
        
        return {
            "status": "success",
            "input_received": {
                "engine_size": data.engine_size,
                "cylinders": data.cylinders,
                "fuel_consumption": data.fuel_consumption
            },
            "predicted_co2_emission": float(prediction)
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, 
            detail=f"خطا در پردازش پیش‌بینی: {str(e)}"
        )