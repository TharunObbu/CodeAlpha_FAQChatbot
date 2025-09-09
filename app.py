import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk

# Download NLTK punkt (first run only)
nltk.download('punkt', quiet=True)

# FAQs dataset
faq_data = {
    "What is CodeAlpha?": "CodeAlpha is an internship program that provides real-world projects.",
    "What is Python?": "Python is a high-level programming language used for AI, data science, and more.",
    "What is Streamlit?": "Streamlit is an open-source framework to build data apps in Python.",
    "How do I contact support?": "You can contact support via the official CodeAlpha website."
}

# Greetings dataset
greetings = ["hi", "hello", "hey", "good morning", "good evening"]

# Questions and answers
questions = list(faq_data.keys())
answers = list(faq_data.values())

# Vectorizer for FAQ similarity
vectorizer = CountVectorizer().fit(questions)
vectors = vectorizer.transform(questions)

def chatbot_response(user_input):
    user_input = user_input.lower().strip()

    # Greeting check
    if user_input in greetings:
        return "Hello! 👋 How can I help you today?"

    # FAQ check
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, vectors)
    index = similarity.argmax()

    if similarity[0][index] < 0.2:
        return "Sorry, I don’t understand that. Try asking about CodeAlpha, Python, or Streamlit."

    return answers[index]

# Streamlit UI
st.title("🤖 FAQ Chatbot")


user_input = st.text_input("Your Question:")

if st.button("Get Answer"):
    response = chatbot_response(user_input)
    st.success(response)
