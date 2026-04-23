import streamlit as st
import pickle
import pandas as pd
import numpy as np

# 🔥 Load model
data = pickle.load(open("model_with_features.pkl", "rb"))
model = data["model"]
features = data["features"]

# ⚙️ Page config
st.set_page_config(page_title="Delhi House Price Predictor", layout="centered")

st.title("🏠 Delhi House Price Prediction App")
st.write("Enter property details below 👇")

# 🔍 DEBUG
with st.expander("🔍 Model Features (Debug)"):
    st.write(features)

# 🔢 Inputs
area = st.number_input("Area (sqft)", 100.0, 10000.0, 1000.0)
bhk = st.number_input("BHK", 1, 10, 2)
bathroom = st.number_input("Bathrooms", 1, 10, 2)
parking = st.number_input("Parking", 0, 5, 1)

# ⚠️ Sanity check
if area / bhk > 500:
    st.warning("⚠️ Area unusually high for given BHK")

# 🚀 Predict button (IMPORTANT)
if st.button("🔥 Predict Price"):

    # 🧠 Feature engineering
    input_dict = {
        "Area": area,
        "BHK": bhk,
        "Bathroom": bathroom,
        "Parking": parking,
        "area_per_bhk": area / bhk if bhk != 0 else 0,
        "bath_per_bhk": bathroom / bhk if bhk != 0 else 0
    }

    input_df = pd.DataFrame([input_dict])

    # 🧱 Add missing columns
    for col in features:
        if col not in input_df.columns:
            input_df[col] = 0

    # 📐 Correct order
    input_df = input_df[features]

    # 🔍 Debug
    with st.expander("📊 Input Data Sent to Model"):
        st.write(input_df)

    # 🤖 Prediction
    pred_log = model.predict(input_df)
    pred = np.expm1(pred_log)

    # 💰 Output
    st.success(f"💰 Estimated Price: ₹ {pred[0]:,.0f}")