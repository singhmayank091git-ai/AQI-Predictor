# Delhi AQI Predictor (EVS Project)

A machine learning web application that predicts tomorrow's Air Quality Index (AQI) for Delhi, displays the AQI category and color, and provides health precautions based on the official **Indian National AQI (CPCB)** scale.

---

## 📌 Project Overview
- **Goal:** Predict tomorrow's AQI for Delhi using a custom-trained Machine Learning model.
- **Standards:** Uses the official Indian Central Pollution Control Board (CPCB) AQI categories and breakpoints (not US AQI).
- **Live Data:** Powered by the Open-Meteo Air Quality API.
- **Web App:** Interactive dashboard built with Streamlit.

---

## 🛠️ Tech Stack
- **Machine Learning & Data:** Python, Pandas, Scikit-Learn, Joblib
- **Web Framework:** Streamlit
- **Visualization:** Plotly
- **Data Source:** CPCB Historical Dataset (Kaggle) & Open-Meteo API

---

## 📁 Folder Structure
```
aqi-predictor/
├── CLAUDE.md                  # Project rules and guidelines
├── README.md                  # Project documentation
├── requirements.txt           # Project dependencies
├── .gitignore                 # Git ignore rules (includes secrets)
├── .streamlit/
│   └── secrets.toml           # API keys and secrets (never committed)
├── design/
│   └── reference/             # Design reference screenshots
├── data/
│   ├── raw/city_day.csv       # CPCB historical data (Delhi)
│   └── processed/delhi_test.csv # Held-out test rows for demo mode
├── notebooks/
│   └── 01_train_model.ipynb   # Colab training notebook
├── models/
│   └── delhi_aqi_model.joblib # Saved trained model
├── src/
│   ├── breakpoints.py         # Official CPCB breakpoint table
│   ├── aqi_calc.py            # AQI calculation logic
│   ├── data_fetch.py          # Open-Meteo API integration
│   ├── features.py            # Feature engineering logic
│   ├── predict.py             # Model inference
│   ├── advice.py              # Health advice & category mapping
│   ├── ui_styles.py           # Custom Streamlit UI styles
│   ├── hero_component.py      # Hero animation component
│   └── chatbot.py             # Optional chatbot helper
└── app.py                     # Streamlit application entry point
```

---

## 🚀 Setup & Installation
1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd aqi-predictor
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
