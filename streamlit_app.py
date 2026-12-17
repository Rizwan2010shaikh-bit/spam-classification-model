import streamlit as st
import tensorflow as tf
import joblib
import numpy as np

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# -------------------------------------------------
# Load the trained ANN and TF-IDF vectorizer once
# -------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("spam_ann_model.keras")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


st.title("Shaikh Rizwan Project")
st.write(
    "Enter an SMS message below. The trained Artificial Neural Network "
    "will predict whether it is spam or a normal message."
)

try:
    model, vectorizer = load_artifacts()
except Exception as error:
    st.error(
        "Could not load the ANN model or TF-IDF vectorizer. "
        "Make sure both files are in the same folder as streamlit_app.py."
    )
    st.code("spam_ann_model.keras\n tfidf_vectorizer.pkl")
    st.caption(f"Technical details: {error}")
    st.stop()

# -------------------------------------------------
# Input box
# -------------------------------------------------
message = st.text_area(
    "Enter your SMS message",
    placeholder="Example: Congratulations! You have won a free prize. Claim now!",
    height=130
)

if st.button("Predict Message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter an SMS message first.")
    else:
        # Convert text into the same TF-IDF features used during training
        message_features = vectorizer.transform([message]).toarray()

        # Predict spam probability
        probability = float(model.predict(message_features, verbose=0)[0][0])

        # The ANN was trained with ham=0 and spam=1
        if probability >= 0.5:
            st.error("🚨 Prediction: SPAM")
            st.write(f"Spam probability: **{probability * 100:.2f}%**")
        else:
            st.success("✅ Prediction: NOT SPAM (HAM)")
            st.write(f"Spam probability: **{probability * 100:.2f}%**")

        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(
            "The probability is the model's score for the SPAM class. "
            "This is a machine-learning prediction, not a guarantee."
        )

st.divider()
st.caption("Powered by TensorFlow/Keras ANN and TF-IDF text vectorization.")
