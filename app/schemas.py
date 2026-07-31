from pydantic import BaseModel

class CarFeatures(BaseModel):
    engine_size: float
    cylinders: int
    fuel_consumption: float