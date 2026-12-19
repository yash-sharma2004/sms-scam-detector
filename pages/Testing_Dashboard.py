import streamlit as st
import pandas as pd
import numpy as np
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
ps = PorterStemmer()

model = pickle.load(open('model.pkl', 'rb'))

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# Testing Dashboard

st.title("SMS Scam Detector Testing Dashboard")

# Store test records
if "test_results" not in st.session_state:
    st.session_state.test_results = []

st.subheader("Test a New SMS")

# Input message
test_sms = st.text_area("Enter a new SMS message")

if st.button("Predict SMS"):

    if test_sms.strip():

        # Preprocess SMS
        transformed_sms = transform_text(test_sms)

        # Vectorize
        vector_input = tfidf.transform([transformed_sms])

        # Predict
        prediction = model.predict(vector_input)[0]

        # Confidence
        probabilities = model.predict_proba(vector_input)[0]
        confidence = np.max(probabilities) * 100

        predicted_label = "Spam" if prediction == 1 else "Not Spam"

        st.session_state.current_test = {
            "Message": test_sms,
            "Predicted": predicted_label,
            "Confidence": confidence
        }

    else:
        st.warning("Please enter an SMS message.")

# Display prediction
if "current_test" in st.session_state:

    result = st.session_state.current_test

    st.write("### Prediction Result")

    if result["Predicted"] == "Spam":
        st.error("This message is Spam!")
    else:
        st.success("This message is Not Spam!")

    st.write(f"Confidence: {result['Confidence']:.2f}%")

    st.divider()

    # Actual label
    st.subheader("What is the correct label?")

    actual_label = st.radio(
        "Select actual category:",
        ["Spam", "Not Spam"],
        key="actual_label"
    )

    if st.button("Save Test Result"):

        st.session_state.test_results.append({
            "Message": result["Message"],
            "Predicted": result["Predicted"],
            "Actual": actual_label,
            "Confidence": result["Confidence"]
        })

        del st.session_state.current_test

        st.success("Test result saved!")
        st.rerun()


# Evaluation dashboard
if st.session_state.test_results:

    st.divider()

    st.header("Model Performance")

    df = pd.DataFrame(st.session_state.test_results)

    y_true = df["Actual"]
    y_pred = df["Predicted"]

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        pos_label="Spam",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        pos_label="Spam",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        pos_label="Spam",
        zero_division=0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy*100:.2f}%")
    col2.metric("Precision", f"{precision*100:.2f}%")
    col3.metric("Recall", f"{recall*100:.2f}%")
    col4.metric("F1 Score", f"{f1*100:.2f}%")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["Not Spam", "Spam"]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Not Spam", "Actual Spam"],
        columns=["Predicted Not Spam", "Predicted Spam"]
    )

    st.dataframe(cm_df)

    st.subheader("Testing History")

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Testing Report",
        csv,
        "sms_testing_report.csv",
        "text/csv"
    )
