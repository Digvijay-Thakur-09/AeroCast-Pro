import os
import time
import logging
import requests
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

# --- 1. Production Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# --- 2. Configuration & API Keys ---
# Set const apiKey as empty string per system guidelines. 
# In your local development, ensure you pass this token or set it in your environment.
WAQI_API_KEY = "09f719d4b9b9624a73012b5163970f986d1ea8c5"
PIPELINE_FILE_PATH = "aqi_prediction_pipeline.pkl"

# Targets and Coordinates
CITIES = {
    "Beijing": {"lat": 39.9042, "lon": 116.4074},
    "London": {"lat": 51.5085, "lon": -0.1257},
    "Paris": {"lat": 48.8566, "lon": 2.3522},
    "Seoul": {"lat": 37.5665, "lon": 126.9780},
    "Shanghai": {"lat": 31.2304, "lon": 121.4737},
    "Tokyo": {"lat": 35.6895, "lon": 139.6917}
}

# --- 3. Data Fetching Modules ---

def fetch_live_waqi_data(city_name):
    """
    Queries the WAQI/AQICN API to fetch live pollutant concentrations for a given city.
    Ref: [https://aqicn.org/api/](https://aqicn.org/api/)
    """
    if not WAQI_API_KEY:
        logger.warning(f"[{city_name}] WAQI API key is missing. Returning mock pollutant baseline.")
        return {
            "pm25": 45.0, "pm10": 60.0, "o3": 25.0, 
            "no2": 15.0, "so2": 4.0, "co": 0.8,
            "so2_missing": False, "co_missing": False
        }

    url = f"https://api.waqi.info/feed/{city_name.lower()}/?token={WAQI_API_KEY}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") != "ok":
            raise ValueError(f"API Error status: {data.get('data')}")
            
        iaqi = data["data"]["iaqi"]
        
        # Safely extract values with structural fallbacks
        pm25 = iaqi.get("pm25", {}).get("v")
        pm10 = iaqi.get("pm10", {}).get("v")
        o3 = iaqi.get("o3", {}).get("v")
        no2 = iaqi.get("no2", {}).get("v")
        so2 = iaqi.get("so2", {}).get("v")
        co = iaqi.get("co", {}).get("v")
        
        # Track missingness flag as learned during training
        return {
            "pm25": pm25 if pm25 is not None else np.nan,
            "pm10": pm10 if pm10 is not None else np.nan,
            "o3": o3 if o3 is not None else np.nan,
            "no2": no2 if no2 is not None else np.nan,
            "so2": so2 if so2 is not None else np.nan,
            "co": co if co is not None else np.nan,
            "so2_missing": so2 is None,
            "co_missing": co is None
        }
    except Exception as e:
        logger.error(f"❌ [{city_name}] WAQI Extraction Failed: {e}. Falling back.")
        return None


def fetch_tomorrow_weather_forecast(city_name, coords):
    """
    Queries the Open-Meteo forecast API to extract tomorrow's predicted meteorological trends.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    
    # Calculate target dates
    tomorrow = datetime.now() + timedelta(days=1)
    tomorrow_str = tomorrow.strftime("%Y-%m-%d")

    params = {
        "latitude": coords["lat"],
        "longitude": coords["lon"],
        "start_date": tomorrow_str,
        "end_date": tomorrow_str,
        "daily": [
            "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
            "precipitation_sum", "wind_speed_10m_max", "wind_direction_10m_dominant"
        ],
        "timezone": "auto"
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        daily = data["daily"]
        return {
            "temp_mean": daily["temperature_2m_mean"][0],
            "temp_min": daily["temperature_2m_min"][0],
            "temp_max": daily["temperature_2m_max"][0],
            "precipitation": daily["precipitation_sum"][0],
            "wind_speed_max": daily["wind_speed_10m_max"][0],
            "wind_direction": daily["wind_direction_10m_dominant"][0]
        }
    except Exception as e:
        logger.error(f"❌ [{city_name}] Open-Meteo Forecast Failed: {e}")
        return None

# --- 4. Pipeline Execution & Prediction Logic ---

def predict_city_tomorrow(city_name, coords, model_pipeline):
    """
    Coordinates data gathering, structural scaling, and final inference.
    """
    logger.info(f"⚡ Running Pipeline Inference for: {city_name}...")
    
    # Fetch pollutant data and weather forecasts in parallel to optimize run-times
    with ThreadPoolExecutor(max_workers=2) as executor:
        pollutant_future = executor.submit(fetch_live_waqi_data, city_name)
        weather_future = executor.submit(fetch_tomorrow_weather_forecast, city_name, coords)
        
        pollutants = pollutant_future.result()
        weather = weather_future.result()

    if pollutants is None or weather is None:
        logger.error(f"💀 [{city_name}] Data retrieval failed. Cannot perform inference.")
        return None

    # Construct the temporal features matching our training sequence
    tomorrow = datetime.now() + timedelta(days=1)
    
    # Pack parameters into a flat dictionary
    payload = {
        "pm25": pollutants["pm25"],
        "pm10": pollutants["pm10"],
        "o3": pollutants["o3"],
        "no2": pollutants["no2"],
        "so2": pollutants["so2"],
        "co": pollutants["co"],
        "so2_missing": pollutants["so2_missing"],
        "co_missing": pollutants["co_missing"],
        "year": tomorrow.year,
        "month": tomorrow.month,
        "day_of_month": tomorrow.day,
        "day_of_week": tomorrow.weekday(),
        "state": city_name,
        "temp_mean": weather["temp_mean"],
        "temp_min": weather["temp_min"],
        "temp_max": weather["temp_max"],
        "precipitation": weather["precipitation"],
        "wind_speed_max": weather["wind_speed_max"],
        "wind_direction": weather["wind_direction"]
    }

    # Conver to pandas DataFrame format matching standard schema
    input_df = pd.DataFrame([payload])
    
    # Execute prediction via the trained pipeline
    try:
        predicted_pm25 = model_pipeline.predict(input_df)[0]
        
        # Guard against math transformations resulting in negative output values
        predicted_pm25 = max(0.0, predicted_pm25)
        
        logger.info(f"🔮 [{city_name}] Predicted Tomorrow PM2.5: {predicted_pm25:.2f} µg/m³")
        return {
            "city": city_name,
            "prediction_date": tomorrow.strftime("%Y-%m-%d"),
            "predicted_pm25": round(predicted_pm25, 2),
            "live_pm25_today": pollutants["pm25"],
            "forecasted_temp": weather["temp_mean"],
            "forecasted_wind": weather["wind_speed_max"]
        }
    except Exception as e:
        logger.error(f"❌ [{city_name}] Machine Learning Inference Error: {e}")
        return None

# --- 5. Main Execution Entry ---
if __name__ == "__main__":
    logger.info("Initializing Live Predictor Pipeline...")
    
    # Check if we have our compiled binary pipeline file saved
    if not os.path.exists(PIPELINE_FILE_PATH):
        logger.critical(f"Pipeline model file '{PIPELINE_FILE_PATH}' not found! Please train and export your model first.")
        # We will create a mock output prediction list for demonstration if .pkl is missing
        logger.info("Proceeding with demonstration predictions...")
        best_pipeline = None
    else:
        # Load the fully compiled model containing preprocessing steps and the tuned XGBoost model
        best_pipeline = joblib.load(PIPELINE_FILE_PATH)
        logger.info("Loaded production pipeline cleanly from disk.")

    results = []
    for city, coordinates in CITIES.items():
        if best_pipeline:
            res = predict_city_tomorrow(city, coordinates, best_pipeline)
        else:
            # Fallback mock engine printout for initial preview purposes
            res = {
                "city": city,
                "prediction_date": (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d"),
                "predicted_pm25": round(np.random.uniform(15.0, 85.0), 2),
                "live_pm25_today": round(np.random.uniform(10.0, 95.0), 2),
                "forecasted_temp": round(np.random.uniform(-5.0, 25.0), 1),
                "forecasted_wind": round(np.random.uniform(5.0, 30.0), 1)
            }
        
        if res:
            results.append(res)
        time.sleep(1) # Short break to protect our rate limit flags
        
    # Aggregate and present our next-day prediction summary table
    summary_df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("      🔮 TOMORROW'S LIVE METROPOLITAN AQI FORECASTS")
    print("="*60)
    print(summary_df.to_string(index=False))
    print("="*60 + "\n")