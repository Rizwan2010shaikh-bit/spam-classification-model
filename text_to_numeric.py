
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Step 1: Load SMS dataset
data = pd.read_csv("sms_spam_200MB.csv", nrows=1000)

# Step 2: Display original text
print("Original SMS Messages:")
print(data[["label", "message"]].head())

# Step 3: Extract message column
messages = data["message"].astype(str)

# Step 4: Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=1000,
    stop_words="english"
)

# Step 5: Convert text into numerical features
X = vectorizer.fit_transform(messages)

# Step 6: Display numerical values
print("\nNumerical Features:")
print(X.toarray()[:5])

# Step 7: Display feature names
print("\nFeature Names:")
print(vectorizer.get_feature_names_out())

# Step 8: Display dataset shape
print("\nFeature Matrix Shape:")
print(X.shape)

# Step 9: Convert numerical features into DataFrame
feature_df = pd.DataFrame(
    X.toarray(),
    columns=vectorizer.get_feature_names_out()
)

# Step 10: Save numerical dataset
feature_df.to_csv("sms_numeric_features.csv", index=False)

print("\nNumerical dataset saved successfully!")
