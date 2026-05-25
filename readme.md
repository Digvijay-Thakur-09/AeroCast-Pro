# AeroCast Pro: AI Air Quality Predictor 🚀

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/XGBoost-v1.7+-orange.svg)](https://xgboost.readthedocs.io/)
[![UI Framework](https://img.shields.io/badge/Streamlit-v1.20+-red.svg)](https://streamlit.io/)

[cite_start]AeroCast Pro is an enterprise-grade, "City-Aware" machine learning system designed to provide highly accurate, generalizable next-day predictions of $PM_{2.5}$ particulate concentrations[cite: 5, 57, 240]. [cite_start]By combining atmospheric telemetry across six major global urban centers—Beijing, London, Paris, Seoul, Shanghai, and Tokyo—this system bridges the gap between historical analytics and real-time production inference[cite: 58].

---

## 📸 Dashboard Interface

---

## 💡 Project Pitch & Core Capabilities
[cite_start]Traditional auto-regressive models operate blindly on localized static historical sequences[cite: 127]. [cite_start]AeroCast Pro resolves these physical limitations by dynamically modeling environmental dispersion physics and time-series momentum[cite: 254, 256, 304]:
* [cite_start]**Live Meteo-Telemetry Ingestion:** Queries the WAQI API for current hourly pollutant concentrations and merges it with tomorrow's 24-hour meteorological forecast via the Open-Meteo API[cite: 224, 229, 304].
* [cite_start]**Defensive Engineering Pipeline:** Implements a multi-threaded Jittered Harvester Engine to safely pull data under strict API limits without suffering from "thundering herd" server rejections[cite: 139, 144].
* [cite_start]**Advanced Feature Physics:** Uses custom mathematical markers like `wind_cleaning_power` to map atmospheric clearance thresholds against structural pollution trends[cite: 254, 256].
* [cite_start]**Operational Memory Protection:** Utilizes a specialized input compilation wrapper (`prepare_input_with_history()`) to safely combine single-row real-time user inputs with cached datasets, ensuring the model never crashes during live inference due to missing sequential rolling windows[cite: 271].

---

## 🛠️ System Architecture Flowchart
[cite_start]The production system automatically executes the following data pipeline every time a user requests an inference[cite: 306]:

---

## 📊 Evolutionary Model Performance
The architecture systematically evolved through three distinct research phases[cite: 152, 241]:

| Model Iteration | Validation Setup | $R^2$ Score | Core Error Metric | Production Limitation / Action |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Baseline Random Forest** [cite: 164] | Block K-Fold [cite: 117] | 0.8797 (Test) [cite: 117] | $12.03~\mu g/m^3$ (RMSE) [cite: 170] | Categorically blind; struggled to extract deep non-linear patterns[cite: 121, 169]. |
| **Phase 2: Tuned XGBoost (Pollutants Only)** [cite: 171] | Shuffled K-Fold [cite: 123] | 0.8908 (Test) [cite: 175] | $7.86~\mu g/m^3$ (MAE) [cite: 175] | Exhibited feature masking; highly susceptible to sudden weather shifts[cite: 174, 185]. |
| **Phase 3: Weather-Enriched XGBoost** [cite: 176] | Shuffled K-Fold [cite: 123] | 0.8915 (Test) [cite: 179] | $7.74~\mu g/m^3$ (MAE) [cite: 180] | Suffered from a severe Volatility Lag Effect on extreme localized target shifts[cite: 249]. |
| **Final Upgrade: AeroCast Pro Pipeline** [cite: 240] | Temporal Splitting [cite: 45] | 0.8875 (Test) [cite: 267] | $7.85~\mu g/m^3$ (MAE) [cite: 266] | **Production Ready.** Resolves volatility lag using custom physics vectors[cite: 244, 253]. |

---

## 📂 Repository File Structure
Your project files are organized to support explicit modular execution and clear system validation[cite: 278, 279]:

```text
AeroCast-Pro/
├── app.py                       # Main enterprise Streamlit user interface & mapping engine [cite: 284]
├── main.py                      # Data cleansing, feature engineering, and model training script 
├── test.py                      # API integration testing sandbox and client validation [cite: 286]
├── aqi_prediction_pipeline.pkl  # Extracted, serialized production machine learning pipeline [cite: 287]
├── ultimate_master_dataset.csv  # Consolidated global historical multi-pollutant training matrix [cite: 288]