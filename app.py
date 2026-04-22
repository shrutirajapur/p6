import streamlit as st
import joblib
import re

# ---------------------------
# Text Cleaning (same as training)
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = text.replace("{product_purchased}", "")
    
    # remove common template noise
    text = text.replace("im having an issue with the product", "")
    text = text.replace("please double check your email address", "")
    text = text.replace("ive tried troubleshooting steps mentioned in the user manual", "")
    
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# ---------------------------
# Load models
# ---------------------------
tfidf = joblib.load("tfidf.pkl")

priority_model = joblib.load("priority_model.pkl")
type_model = joblib.load("type_model.pkl")
time_model = joblib.load("time_model.pkl")

le_priority = joblib.load("le_priority.pkl")
le_type = joblib.load("le_type.pkl")

# ---------------------------
# UI
# ---------------------------
st.title("🎫 Customer Support Ticket Analyzer")

subject = st.text_input("Ticket Subject")
description = st.text_area("Ticket Description")

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict"):

    if subject.strip() == "" and description.strip() == "":
        st.warning("Please enter ticket details")

    else:
        # Combine (IMPORTANT - same as training)
        text = (subject * 3) + " " + description
        text = clean_text(text)

        # Clean text
        text = clean_text(text)

        # TF-IDF transform
        X = tfidf.transform([text])

        # Predictions
        pr_pred = priority_model.predict(X)[0]
        ty_pred = type_model.predict(X)[0]
        tm_pred = time_model.predict(X)[0]

        # Decode labels
        priority_label = le_priority.inverse_transform([pr_pred])[0]
        type_label = le_type.inverse_transform([ty_pred])[0]

        # Time formatting (regression assumed)
        hours = abs(float(tm_pred))
        hours = min(hours, 24 * 30)

        if hours < 1:
            time_output = f"{round(hours * 60)} minutes"
        elif hours < 24:
            time_output = f"{round(hours, 2)} hours"
        else:
            time_output = f"{round(hours / 24, 2)} days"

        # Output
        st.subheader("🔍 Prediction Results")

        st.success(f"Priority: {priority_label}")
        st.info(f"Ticket Type: {type_label}")
        st.warning(f"Estimated Resolution Time: {time_output}")