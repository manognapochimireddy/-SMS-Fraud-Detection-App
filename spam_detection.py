import pandas as pd
import re
import nltk
import pickle
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

STOP_WORDS = set(stopwords.words("english"))

ps = PorterStemmer()

def clean_text(text):
    # Convert to lowercase
    text = text.lower()

    # Remove special characters, punctuation, and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Split into words
    words = text.split()

    # Remove stopwords and apply stemming
    words = [
        ps.stem(word)
        for word in words
        if word not in STOP_WORDS
    ]

    # Join words back into a sentence
    return " ".join(words)

# ==========================
# READ THE DATASET
# ==========================
df = pd.read_csv("spam.csv", header=None, skiprows=1)

# Split the single column into Label and Message
df[['Label', 'Message']] = df[0].str.split(r'\s+', n=1, expand=True)

# Convert ham and spam to numbers
df['Label'] = df['Label'].map({
    'ham': 0,
    'spam': 1
})

# Keep only required columns
df = df[['Label', 'Message']]

# ==========================
# DISPLAY FIRST 5 ROWS
# ==========================
print("First 5 Rows:")
print(df.head())

# ==========================
# CHECK FOR MISSING VALUES
# ==========================
print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# ==========================
# CHECK FOR DUPLICATE ROWS
# ==========================
print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()
print("Duplicate rows removed successfully!")

# ==========================
# CLEAN THE MESSAGE COLUMN
# ==========================
df['Message'] = df['Message'].apply(clean_text)

print("\nCleaned Messages:")
print(df.head())

# ==========================
# DATASET INFORMATION
# ==========================
print("\nDataset Information:")
print(df.info())

# ==========================
# DATASET SHAPE
# ==========================
print("\nDataset Shape:", df.shape)

# ==========================
# SAVE CLEANED DATASET
# ==========================
df.to_excel("spam_cleaned.xlsx", index=False)

print("\nDataset preprocessing completed successfully!")
from sklearn.feature_extraction.text import TfidfVectorizer

# Input messages
X = df['Message']

# Output labels
y = df['Label']

# Create TF-IDF object
tfidf = TfidfVectorizer()

# Convert text into numbers
X_tfidf = tfidf.fit_transform(X)

print("TF-IDF Shape:", X_tfidf.shape)
# ==========================
# TRAIN-TEST SPLIT
# ==========================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==========================
# TRAIN THE MODEL
# ==========================
from sklearn.naive_bayes import MultinomialNB

# Create the model
model = MultinomialNB()

# Train the model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# ==========================
# MAKE PREDICTIONS
# ==========================
y_pred = model.predict(X_test)

# ==========================
# EVALUATE THE MODEL
# ==========================
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\n==========================")
print("MODEL EVALUATION")
print("==========================")

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")
# Save accuracy
with open("accuracy.pkl", "wb") as file:
    pickle.dump(accuracy, file)
# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================
# TEST THE MODEL WITH NEW MESSAGES
# ==========================
print("\n==========================")
print("TESTING NEW MESSAGES")
print("==========================")

new_messages = [
    "Congratulations! You have won a free iPhone. Click here to claim.",
    "Hi, are we meeting today at 5 PM?",
    "URGENT! Your account has been selected for a cash prize.",
    "Please submit your assignment before tomorrow."
]

# Clean the messages
cleaned_messages = [clean_text(msg) for msg in new_messages]

# Convert to TF-IDF
new_messages_tfidf = tfidf.transform(cleaned_messages)

# Predict
predictions = model.predict(new_messages_tfidf)

# Display results
for msg, pred in zip(new_messages, predictions):
    print("\nMessage:", msg)
    if pred == 1:
        print("Prediction: Spam")
    else:
        print("Prediction: Ham")
        # ==========================
# SAVE THE MODEL
# ==========================
import pickle

# Save the trained model
with open("spam_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save the TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("\nModel and TF-IDF Vectorizer saved successfully!")
