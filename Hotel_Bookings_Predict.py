
import streamlit as st
import pandas as pd
import joblib

# Page configuration

st.set_page_config(
    page_title="Hotel Cancellation Prediction",
    page_icon="🏨",
    layout="centered"
)

# Load saved model

model = joblib.load("Models/best_model.pkl")

# Application title

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Enter hotel booking details to predict whether "
    "the booking will be cancelled."
)

st.divider()

# Customer booking details

hotel = st.selectbox(
    "Hotel Type",
    ["City Hotel", "Resort Hotel"]
)

lead_time = st.number_input(
    "Lead Time (Days)",
    min_value=0,
    max_value=1000,
    value=30
)

arrival_date_month = st.selectbox(
    "Arrival Month",
    [
        "January", "February", "March",
        "April", "May", "June",
        "July", "August", "September",
        "October", "November", "December"
    ]
)

stays_in_weekend_nights = st.number_input(
    "Weekend Nights",
    min_value=0,
    value=1
)

stays_in_week_nights = st.number_input(
    "Week Nights",
    min_value=0,
    value=2
)

adults = st.number_input(
    "Adults",
    min_value=0,
    value=2
)

children = st.number_input(
    "Children",
    min_value=0,
    value=0
)

meal = st.selectbox(
    "Meal Type",
    ["BB", "HB", "FB", "SC", "Undefined"]
)

market_segment = st.selectbox(
    "Market Segment",
    [
        "Online TA", "Offline TA/TO",
        "Direct", "Groups", "Corporate",
        "Complementary", "Aviation", "Undefined"
    ]
)

distribution_channel = st.selectbox(
    "Distribution Channel",
    ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
)

is_repeated_guest = st.selectbox(
    "Repeated Guest",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

previous_cancellations = st.number_input(
    "Previous Cancellations",
    min_value=0,
    value=0
)

deposit_type = st.selectbox(
    "Deposit Type",
    ["No Deposit", "Non Refund", "Refundable"]
)

customer_type = st.selectbox(
    "Customer Type",
    ["Transient", "Transient-Party", "Contract", "Group"]
)

adr = st.number_input(
    "Average Daily Rate (ADR)",
    min_value=0.0,
    value=100.0
)

total_of_special_requests = st.number_input(
    "Total Special Requests",
    min_value=0,
    value=0
)

st.divider()

# Prediction button

if st.button("Predict Booking Status", type="primary"):

    input_data = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": arrival_date_month,
        "stays_in_weekend_nights": stays_in_weekend_nights,
        "stays_in_week_nights": stays_in_week_nights,
        "adults": adults,
        "children": children,
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations": previous_cancellations,
        "deposit_type": deposit_type,
        "customer_type": customer_type,
        "adr": adr,
        "total_of_special_requests": total_of_special_requests
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Booking is likely to be CANCELLED ❌")
    else:
        st.success("Booking is likely to be NOT CANCELLED ✅")
