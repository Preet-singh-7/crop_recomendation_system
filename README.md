# 🌱 Crop Recommendation System

A machine learning web app that recommends the best crop based on soil nutrients and weather conditions.

---

## 📁 Files

| File | Description |
|---|---|
| `train_model.py` | Trains the Random Forest model and saves `crop_model.pkl` |
| `app.py` | Streamlit web app for crop prediction |
| `Crop_recommendation.csv` | Dataset (2200 records, 22 crops) |
| `requirements.txt` | Python dependencies |

---

## 🚀 How to Run (Mac + VS Code)

### Step 1 — Install dependencies
Open Terminal and run:
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python train_model.py
```
This creates `crop_model.pkl` in the same folder.

### Step 3 — Launch the web app
```bash
streamlit run app.py
```
The app opens automatically at: **http://localhost:8501**

---

## 🌾 Supported Crops
rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean,
blackgram, lentil, pomegranate, banana, mango, grapes, watermelon,
muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee

---

## 📊 Input Features
| Feature | Description |
|---|---|
| N | Nitrogen content in soil (kg/ha) |
| P | Phosphorus content in soil (kg/ha) |
| K | Potassium content in soil (kg/ha) |
| Temperature | In °C |
| Humidity | In % |
| pH | Soil pH (0–14) |
| Rainfall | In mm |
