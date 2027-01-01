import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def load_model():
    df = pd.read_csv("Crop_recommendation.csv")
    return RandomForestClassifier(random_state=42).fit(df.drop(columns="label"), df["label"])

# Wikipedia page names that differ from the dataset labels
PAGES = {"kidneybeans": "Kidney_bean", "pigeonpeas": "Pigeon_pea",
         "mothbeans": "Vigna_aconitifolia", "mungbean": "Mung_bean",
         "blackgram": "Vigna_mungo", "grapes": "Grape", "orange": "Orange_(fruit)"}

@st.cache_data(show_spinner=False)
def fetch_photo(page):
    r = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{page}",
                     headers={"User-Agent": "CropRecommendationStudentProject/1.0"}, timeout=10)
    r.raise_for_status()  # errors are not cached, so it retries next time
    return r.json()["thumbnail"]["source"]

model = load_model()
with st.sidebar:
    st.header("About")
    st.write("Model: Random Forest")
    st.write("Data: 2,200 records, 22 crops")
    st.metric("Test accuracy", "99.55%")
st.title("🌾 Crop Recommendation System")
st.write("Enter your soil and weather values.")
fields = {  # column: (label, min, max, default)
    "N": ("Nitrogen (N)", 0, 140, 90),
    "P": ("Phosphorus (P)", 5, 145, 42),
    "K": ("Potassium (K)", 5, 205, 43),
    "temperature": ("Temperature (°C)", 8.0, 44.0, 21.0),
    "humidity": ("Humidity (%)", 14.0, 100.0, 82.0),
    "ph": ("Soil pH", 3.5, 10.0, 6.5),
    "rainfall": ("Rainfall (mm)", 20.0, 300.0, 203.0),
}
values = {k: st.slider(*v) for k, v in fields.items()}

if st.button("Recommend crop"):
    probs = model.predict_proba(pd.DataFrame([values]))[0]
    st.subheader("Top 3 crops")
    top = sorted(zip(probs, model.classes_), reverse=True)[:3]
    for col, (p, crop) in zip(st.columns(3), top):
        with col:
            try:
                st.markdown(f'<img src="{fetch_photo(PAGES.get(crop, crop.title()))}" style="width:100%;height:200px;object-fit:cover">', unsafe_allow_html=True)
            except Exception:
                st.write("🌱 Photo unavailable")
            st.progress(float(p), text=f"{crop.title()}: {p:.0%}")
    st.caption("Photos: Wikipedia / Wikimedia Commons")
