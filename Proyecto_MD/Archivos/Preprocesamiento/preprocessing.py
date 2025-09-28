import pandas as pd
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

def clean_tokenize(text: str):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [w for w in text.split() if w and w not in stop_words]
    return tokens
def plot_top(counter_pairs, title):
    words = [w for w,_ in counter_pairs][::-1]
    counts = [c for _,c in counter_pairs][::-1]
    plt.figure(figsize=(6,6))
    plt.barh(words, counts)
    plt.title(title)
    plt.tight_layout()
    plt.show()
# Contadores globales por clase

