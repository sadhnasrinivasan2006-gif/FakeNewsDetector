import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocess import preprocess

def plot_distribution():
    data = preprocess()

    plt.figure(figsize=(6,4))
    sns.countplot(x='label', data=data)
    plt.title("Fake vs Real News Distribution")

    plt.savefig("data/distribution.png")
    plt.close()