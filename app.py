import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

# Title
st.title("🚗 Car Price Prediction App")

# Load dataset
df = pd.read_csv("cleaned_car_dekho_data.csv")

# Fill missing values
for col in df.columns:

    if pd.api.types.is_numeric_dtype(df[col]):

        df[col] = df[col].fillna(df[col].median())

    else:

        df[col] = df[col].fillna(df[col].mode()[0])

# Encode text columns
le = LabelEncoder()

for col in df.columns:

    try:
        df[col] = pd.to_numeric(df[col])

    except:
        df[col] = le.fit_transform(df[col].astype(str))

# Features and target
X = df.drop(columns=['selling_price'])

y = df['selling_price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# User Inputs
st.header("Enter Car Details")

km_driven = st.number_input("KM Driven", value=50000)

fuel = st.selectbox("Fuel", [0, 1, 2])

seller_type = st.selectbox("Seller Type", [0, 1])

transmission = st.selectbox("Transmission", [0, 1])

owner = st.selectbox("Owner", [0, 1, 2, 3])

brand = st.number_input("Brand Number", value=1)

car_age = st.number_input("Car Age", value=5)

# Predict Button
if st.button("Predict Price"):

    input_data = np.array([[

        km_driven,
        fuel,
        seller_type,
        transmission,
        owner,
        brand,
        car_age

    ]])

    prediction = model.predict(input_data)

    st.success(f"Predicted Car Price: ₹ {prediction[0]:,.2f}")

# Dataset Preview
st.header("Dataset Preview")

st.dataframe(df.head())