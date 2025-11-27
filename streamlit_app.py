import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk

# Download required NLTK data
nltk.download('stopwords')

# Initialize stemmer
port_stem = PorterStemmer()

# Function for text preprocessing
def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

# Load the saved model and vectorizer
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open('trained_model.sav', 'rb'))
        vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
        return model, vectorizer
    except FileNotFoundError:
        st.error("Error: Model files not found. Please ensure trained_model.sav and vectorizer.pkl exist.")
        return None, None

# Set page config
st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered"
)

# Main app
def main():
    # Load model and vectorizer
    model, vectorizer = load_model()
    
    if model is None or vectorizer is None:
        return

    # App title and description
    st.title("Twitter Sentiment Analysis 🐦")
    st.markdown("""
    Analyze the sentiment of your tweet! Enter your text below to determine if it's positive or negative.
    """)

    # Text input
    tweet_input = st.text_area("Enter your tweet here:", height=100)

    # Add a analyze button
    if st.button("Analyze Sentiment"):
        if tweet_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing..."):
                # Preprocess the input
                stemmed_text = stemming(tweet_input)
                # Vectorize the text
                vectorized_text = vectorizer.transform([stemmed_text])
                # Make prediction
                prediction = model.predict(vectorized_text)

                # Display result with proper styling
                st.markdown("### Result:")
                if prediction[0] == 1:
                    st.success("😊 Positive Tweet!")
                else:
                    st.error("😔 Negative Tweet!")

                # Show processed text (optional, can be expanded)
                with st.expander("See text processing details"):
                    st.write("Original text:", tweet_input)
                    st.write("Processed text:", stemmed_text)

    # Add some information about the model
    st.markdown("---")
    st.markdown("""
    ### About
    This sentiment analysis model is trained on the Sentiment140 dataset and can classify tweets as positive or negative.
    The model uses:
    - Text preprocessing (stemming, removing special characters)
    - TF-IDF vectorization
    - Logistic Regression classifier
    """)

if __name__ == "__main__":
    main()