

import streamlit as st
import numpy as np
import pandas as pd
import pickle

# Load model, scaler, PCA
model = pickle.load(open("credit_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
pca = pickle.load(open("pca.pkl", "rb"))

st.title("German Credit Risk Prediction App")
st.write("Enter customer details to predict Good/Bad Credit Risk.")

# User Inputs
ID = st.number_input("Customer ID", min_value=1, value=1)
Age = st.number_input("Age", min_value=18, max_value=100, value=30)
Sex = st.selectbox("Sex", ["male", "female"])
Housing = st.selectbox("Housing", ["own", "rent", "free"])
Saving = st.selectbox("Saving accounts", ["little", "moderate", "rich", "quite rich", "Unknown"])
Checking = st.selectbox("Checking account", ["little", "moderate", "rich", "Unknown"])
Job = st.selectbox("Job", [0, 1, 2, 3])
CreditAmount = st.number_input("Credit Amount", min_value=0, value=1000)
Duration = st.number_input("Duration in Months", min_value=1, value=12)
Purpose = st.selectbox(
    "Purpose",
    ["business", "car", "domestic appliances", "education",
     "furniture/equipment", "radio/TV", "repairs", "vacation/others"]
)

# Encode categorical inputs
label_maps = {
    "Sex": {"male": 1, "female": 0},
    "Housing": {"own": 2, "rent": 1, "free": 0},
    "Saving accounts": {"little": 0, "moderate": 1, "rich": 2, "quite rich": 3, "Unknown": 4},
    "Checking account": {"little": 0, "moderate": 1, "rich": 2, "Unknown": 3}
}

Sex = label_maps["Sex"][Sex]
Housing = label_maps["Housing"][Housing]
Saving = label_maps["Saving accounts"][Saving]
Checking = label_maps["Checking account"][Checking]

# One-hot encoding for Purpose
purpose_values = {p: 0 for p in ["business","car","domestic appliances","education",
                                 "furniture/equipment","radio/TV","repairs","vacation/others"]}
purpose_values[Purpose] = 1

# Build final input in exact order
input_data = pd.DataFrame([{
    "ID": ID,
    "Age": Age,
    "Sex": Sex,
    "Job": Job,
    "Housing": Housing,
    "Saving accounts": Saving,
    "Checking account": Checking,
    "Credit amount": CreditAmount,
    "Duration": Duration,
    "business": purpose_values["business"],
    "car": purpose_values["car"],
    "domestic appliances": purpose_values["domestic appliances"],
    "education": purpose_values["education"],
    "furniture/equipment": purpose_values["furniture/equipment"],
    "radio/TV": purpose_values["radio/TV"],
    "repairs": purpose_values["repairs"],
    "vacation/others": purpose_values["vacation/others"]
}])

# Scale and apply PCA
scaled = scaler.transform(input_data)
pca_features = pca.transform(scaled)

# Predict
prediction = model.predict(pca_features)[0]

# Display correct label
# Assumes model outputs 0=BAD, 1=GOOD
risk_label = "GOOD" if prediction == 1 else "BAD"

st.write(f"Customer Credit Risk: **{risk_label}**")
