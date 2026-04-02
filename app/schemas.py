from pydantic import BaseModel

class AQIInput(BaseModel):
    CO: float
    PT08_S1: float
    NMHC: float
    C6H6: float
    PT08_S2: float
    NOx: float
    PT08_S3: float
    NO2: float
    PT08_S4: float
    PT08_S5: float
    T: float
    RH: float
    AH: float

class ForecastInput(BaseModel):
    steps: int = 7

class RecommendInput(BaseModel):
    city: str

class ClusterInput(BaseModel):
    aqi_value: float
    co_value: float
    ozone_value: float
    no2_value: float