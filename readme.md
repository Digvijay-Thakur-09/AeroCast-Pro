# AeroCast Pro: AI Air Quality Predictor 🚀

![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)  
![ML Framework](https://img.shields.io/badge/XGBoost-v1.7+-orange.svg)  
![UI Framework](https://img.shields.io/badge/Streamlit-v1.20+-red.svg)

AeroCast Pro is an enterprise-grade, "City-Aware" machine learning system designed to provide highly accurate, generalizable next-day predictions of PM2.5 particulate concentrations. By combining atmospheric telemetry across six major global urban centers—Beijing, London, Paris, Seoul, Shanghai, and Tokyo—this system bridges the gap between historical analytics and real-time production inference.

---

# 📸 Dashboard Interface

---

# 💡 Project Pitch & Core Capabilities

Traditional auto-regressive models operate blindly on localized static historical sequences. AeroCast Pro resolves these physical limitations by dynamically modeling environmental dispersion physics and time-series momentum.

### Live Meteo-Telemetry Ingestion
Queries the WAQI API for current hourly pollutant concentrations and merges it with tomorrow's 24-hour meteorological forecast via the Open-Meteo API.

### Defensive Engineering Pipeline
Implements a multi-threaded Jittered Harvester Engine to safely pull data under strict API limits without suffering from "thundering herd" server rejections.

### Advanced Feature Physics
Uses custom mathematical markers like `wind_cleaning_power` to map atmospheric clearance thresholds against structural pollution trends.

### Operational Memory Protection
Utilizes a specialized input compilation wrapper (`prepare_input_with_history()`) to safely combine single-row real-time user inputs with cached datasets, ensuring the model never crashes during live inference due to missing sequential rolling windows.

---

# 🛠️ System Architecture Flowchart

The production system automatically executes the following data pipeline every time a user requests an inference.

---

# 📊 Evolutionary Model Performance

The architecture systematically evolved through three distinct research phases:

| Model Iteration | Validation Setup | R² Score | Core Error Metric | Production Limitation / Action |
|---|---|---|---|---|
| **Phase 1: Baseline Random Forest** | Block K-Fold | 0.8797 (Test) | 12.03 μg/m³ (RMSE) | Categorically blind; struggled to extract deep non-linear patterns. |
| **Phase 2: Tuned XGBoost (Pollutants Only)** | Shuffled K-Fold | 0.8908 (Test) | 7.86 μg/m³ (MAE) | Exhibited feature masking; highly susceptible to sudden weather shifts. |
| **Phase 3: Weather-Enriched XGBoost** | Shuffled K-Fold | 0.8915 (Test) | 7.74 μg/m³ (MAE) | Suffered from a severe Volatility Lag Effect on extreme localized target shifts. |
| **Final Upgrade: AeroCast Pro Pipeline** | Temporal Splitting | 0.8875 (Test) | 7.85 μg/m³ (MAE) | **Production Ready.** Resolves volatility lag using custom physics vectors. |

---

# 📂 Repository File Structure

Your project files are organized to support explicit modular execution and clear system validation.

```text
AeroCast-Pro/
├── app.py                       # Main enterprise Streamlit user interface & mapping engine
├── main.py                      # Data cleansing, feature engineering, and model training script
├── test.py                      # API integration testing sandbox and client validation
├── aqi_prediction_pipeline.pkl  # Extracted, serialized production machine learning pipeline
├── ultimate_master_dataset.csv  # Consolidated global historical multi-pollutant training matrix
