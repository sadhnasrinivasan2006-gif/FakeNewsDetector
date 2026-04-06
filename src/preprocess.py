import pandas as pd

def load_data():
    fake = pd.read_csv("data/Fake.csv")
    true = pd.read_csv("data/True.csv")

    fake["label"] = 0
    true["label"] = 1

    data = pd.concat([fake, true])
    data = data.sample(frac=1).reset_index(drop=True)

    return data

def preprocess():
    data = load_data()

    # Combine title + text (important for this dataset)
    if "title" in data.columns:
        data["text"] = data["title"] + " " + data["text"]

    data["text"] = data["text"].astype(str).str.lower()

    return data