from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Example training data
texts = [
    "I am so happy",
    "This is amazing",
    "I feel sad",
    "I am angry now",
    "I love this",
    "I hate everything",
    "I am depressed",
    "I feel joyful"
]

emotions = [
    "happy",
    "happy",
    "sad",
    "angry",
    "happy",
    "angry",
    "sad",
    "happy"
]

# Convert text to vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Train model
model = MultinomialNB()
model.fit(X, emotions)

# Ask user input
user_text = input("Enter a sentence: ")
user_vector = vectorizer.transform([user_text])
prediction = model.predict(user_vector)

print("Emotion detected:", prediction[0])