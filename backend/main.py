from fastapi import FastAPI
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = FastAPI()


texts = [
    "patient has fever and cough",
    "blood test results are normal",
    "severe chest pain and shortness of breath",
    "routine checkup and vaccination",
    "high sugar levels detected",
    "healthy patient no issues"
]

# Labels: 1 = Critical, 0 = Normal
labels = [1, 0, 1, 0, 1, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

@app.get("/")
def home():
    return {"message": "AI API Running"}


@app.get("/predict")
def predict(text: str):
    X_input = vectorizer.transform([text])
    prediction = model.predict(X_input)

    return {
        "input": text,
        "result": "Critical" if prediction[0] == 1 else "Normal"
    }