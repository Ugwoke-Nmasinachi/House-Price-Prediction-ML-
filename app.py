import streamlit as st
import pandas as pd
import joblib

df = pd.read_csv('cleaned.csv')

#load the model and scaler (cuz we scaled it)
model = joblib.load("ridge.pkl")
scaler = joblib.load("scaler.pkl")

#Heading
st.title('California Housing Price Prediction App')

#inputs
longitude = st.number_input("Enter Longitude: ")
latitude = st.number_input("Enter Latitude: ")
housing_median_age = st.number_input("Enter House median age: ")
total_rooms = st.number_input("Enter Total no of rooms: ")
total_bedrooms = st.number_input("Enter Total no of bedrooms: ")
population = st.number_input("Enter Population: ")
households = st.number_input("Enter No of households: ")
median_income = st.number_input("Enter Median income: ")
is_predict_clicked = st.button("Predict House price")
#creating the input df
input_df = pd.DataFrame({
    "longitude": [longitude],
    "latitude": [latitude],
    "housing_median_age": [housing_median_age],
    "total_rooms": [total_rooms],
    "total_bedrooms": [total_bedrooms],
    "population": [population],
    "households": [households],
    "median_income": [median_income]
})
#scale the input
input_df_scaled = scaler.transform(input_df)

if is_predict_clicked:
    prediction = model.predict(input_df_scaled) #this is the same way we gave the model test dataset to 
    st.success(f"Predicted House Price: ${prediction[0]:.2f}") #.success, just makes the text green to show success