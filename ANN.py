
# SMS SPAM DETECTION USING ANN
# TensorFlow and Keras

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# STEP 1: LOAD DATASET
# --------------------------------

print("Loading SMS Dataset...")

data = pd.read_csv(
    "sms_spam_200MB.csv",
    nrows=20000
)

print(data.head())
print("Dataset Shape:", data.shape)

# --------------------------------
# STEP 2: PREPARE INPUT AND OUTPUT
# --------------------------------

X = data["message"].astype(str)

# Convert labels into numbers
y = data["label"].map({
    "ham": 0,
    "spam": 1
})

# --------------------------------
# STEP 3: SPLIT DATASET
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# --------------------------------
# STEP 4: TF-IDF VECTORIZATION
# --------------------------------

print("Converting Text into Numbers...")

vectorizer = TfidfVectorizer(
    max_features=1000,
    stop_words="english",
    dtype=np.float32
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Convert sparse matrices to dense arrays
X_train = X_train.toarray()
X_test = X_test.toarray()

print("Numerical Training Shape:", X_train.shape)
print("Numerical Testing Shape:", X_test.shape)

# --------------------------------
# STEP 5: BUILD ANN MODEL
# --------------------------------

print("Creating ANN Model...")

model = tf.keras.Sequential([

    # Input Layer
    tf.keras.layers.Input(shape=(X_train.shape[1],)),

    # Hidden Layer 1
    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    # Hidden Layer 2
    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    # Output Layer
    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )

])

# --------------------------------
# STEP 6: COMPILE MODEL
# --------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------
# STEP 7: TRAIN ANN MODEL
# --------------------------------

print("\nTraining ANN Model...")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# --------------------------------
# STEP 8: TEST MODEL
# --------------------------------

print("\nTesting ANN Model...")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("Test Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)

# --------------------------------
# STEP 9: PREDICTION
# --------------------------------

predictions = model.predict(X_test)

predicted_labels = (
    predictions >= 0.5
).astype(int).flatten()

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predicted_labels,
        target_names=["Ham", "Spam"],
        zero_division=0
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predicted_labels
    )
)

# --------------------------------
# STEP 10: SAVE MODEL
# --------------------------------

model.save("spam_ann_model.keras")

joblib.dump(
    vectorizer,
    "tfidf_vectorizer.pkl"
)

print("\nANN Model Saved Successfully!")

# --------------------------------
# STEP 11: TRAINING GRAPH
# --------------------------------

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)

plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")

plt.title("ANN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")

plt.title("ANN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("ann_training_graph.png")
plt.show()

# --------------------------------
# PRACTICAL COMPLETED
# --------------------------------

print("\nSMS SPAM DETECTION PRACTICAL COMPLETED!")
