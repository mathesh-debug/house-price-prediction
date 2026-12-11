"""Streamlit app that predicts house prices with the saved Linear Regression model."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")


@st.cache_resource
def load_model():
    return joblib.load("house_model.pkl")


saved = load_model()
model, ranges = saved["model"], saved["ranges"]

st.title("🏠 House Price Prediction")
st.write("Enter the property details to estimate its sale price (Ames, Iowa, USA, 2006-2010).")


def number(label, column):
    low, middle, high = ranges[column]
    return st.number_input(label, min_value=low, max_value=high, value=middle)


with st.form("house"):
    left, right = st.columns(2)
    with left:
        quality = st.slider("Overall quality (1 = poor, 10 = excellent)", 1, 10, 6)
        living = number("Living area (sq ft)", "Gr Liv Area")
        basement = number("Basement area (sq ft)", "Total Bsmt SF")
        lot = number("Lot area (sq ft)", "Lot Area")
        neighborhood = st.selectbox("Neighborhood code", saved["neighborhoods"])
    with right:
        bedrooms = number("Bedrooms", "Bedroom AbvGr")
        bathrooms = number("Full bathrooms", "Full Bath")
        garage = number("Garage capacity (cars)", "Garage Cars")
        built = number("Year built", "Year Built")
        remodelled = number("Year remodelled (same as built if never)", "Year Remod/Add")
    submitted = st.form_submit_button("Predict price")

if submitted:
    if remodelled < built:
        st.error("Year remodelled cannot be earlier than year built.")
    else:
        house = pd.DataFrame([{
            "Overall Qual": quality, "Gr Liv Area": living, "Total Bsmt SF": basement,
            "Lot Area": lot, "Bedroom AbvGr": bedrooms, "Full Bath": bathrooms,
            "Garage Cars": garage, "Year Built": built, "Year Remod/Add": remodelled,
            "Neighborhood": neighborhood,
        }])
        price = model.predict(house[saved["features"]])[0]
        st.success(f"Estimated price: ${price:,.0f}")
        st.caption(f"Typical error on test data: about ${saved['mae']:,.0f}")
