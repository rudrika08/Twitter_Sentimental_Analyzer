import pickle
from flask import Flask, request, jsonify
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk

# Download required NLTK data
nltk.download('stopwords')

# Initialize stemmer
port_stem = PorterStemmer()

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

# Load the saved model and vectorizer
try:
    model = pickle.load(open('trained_model.sav', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
except FileNotFoundError:
    print("Error: Model files not found. Please ensure trained_model.sav and vectorizer.pkl exist.")
    exit(1)

# Initialize Flask app
app = Flask(__name__)

def predict_sentiment(text):
    # Preprocess the input text
    stemmed_text = stemming(text)
    # Vectorize the text
    vectorized_text = vectorizer.transform([stemmed_text])
    # Make prediction
    prediction = model.predict(vectorized_text)
    return "Positive" if prediction[0] == 1 else "Negative"

# Console version
def run_console():
    while True:
        # Get input from user
        user_input = input("\nEnter a tweet (or 'quit' to exit): ")
        
        if user_input.lower() == 'quit':
            break
        
        # Get prediction
        result = predict_sentiment(user_input)
        print(f"Sentiment: {result}")

# Flask routes
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400

        text = data['text']
        sentiment = predict_sentiment(text)

        return jsonify({
            'text': text,
            'sentiment': sentiment
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def home():
    return """
    <h1>Twitter Sentiment Analysis API</h1>
    <p>Send POST request to /predict with JSON payload: {"text": "your tweet here"}</p>
    """

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--api':
        # Run as Flask API
        app.run(debug=True, port=5000)
    else:
        # Run as console application
        run_console()