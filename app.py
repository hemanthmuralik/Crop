import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def load_model():
    df = pd.read_csv("Crop_recommendation.csv")
    return RandomForestClassifier(random_state=42).fit(df.drop(columns="label"), df["label"])

model = load_model()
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
    for p, crop in sorted(zip(probs, model.classes_), reverse=True)[:3]:
        st.progress(float(p), text=f"{crop.title()}: {p:.0%}")
