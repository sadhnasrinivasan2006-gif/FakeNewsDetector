import pickle

def load_model():
    with open("model/model.pkl", "rb") as f:
        model, vectorizer = pickle.load(f)
    return model, vectorizer

def predict_news(text):
    model, vectorizer = load_model()
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]

    return "REAL" if prediction == 1 else "FAKE"