
import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# Page settings
st.set_page_config(
    page_title="Spam Message Detection",
    page_icon="📩",
    layout="centered"
)

# Download stopwords only if needed
try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

STOP_WORDS = set(stopwords.words("english"))

# Load saved model and TF-IDF vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Initialize stemmer
ps = PorterStemmer()

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stopwords.words('english')
    ]

    return " ".join(words)


# Application title
st.markdown("""
<h1>📩 Spam Message Detection</h1>

<p style="
text-align:center;
font-size:18px;
color:gray;">
Enter a message below to check whether it is Spam or Ham.
</p>

""", unsafe_allow_html=True)

message = st.text_area(
    "Enter your message:",
    height=180,
    placeholder="Type or paste your message here..."
)


if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message")

    else:
        cleaned_message = clean_text(message)

        message_tfidf = tfidf.transform([cleaned_message])

        prediction = model.predict(message_tfidf)

        if prediction[0] == 1:
            st.error("🚨 This message is Spam")
        else:
            st.success("✅ This message is Ham")
