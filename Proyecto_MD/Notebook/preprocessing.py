import pandas as pd
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

try:
    _ = stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


def clean_tokenize(text: str) -> List[str]:

    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [w for w in text.split() if w and w not in stop_words]
    return tokens

def plot_top(counter_pairs: List[Tuple[str, int]], title: str) -> None:

    words = [w for w, _ in counter_pairs][::-1]
    counts = [c for _, c in counter_pairs][::-1]
    plt.figure(figsize=(6,6))
    plt.barh(words, counts)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def _tokens_to_string(tokens: List[str]) -> str:
    return " ".join(tokens)

def _clean_text_field(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).map(clean_tokenize).map(_tokens_to_string)


def preview_clean_sample(
    path_in: str,
    n: int = 10,
    chunksize: int = 50_000,
    keep_separate_fields: bool = True,
    drop_short_reviews: Optional[int] = 3,
    drop_duplicates: bool = True,
) -> pd.DataFrame:

    buffer_rows = []
    seen = set()

    for chunk in pd.read_csv(
        path_in,
        header=None,
        names=["qualification", "title", "content"],
        chunksize=chunksize
    ):
        sub = chunk.dropna(subset=["qualification", "content"]).copy()
        sub["qualification"] = sub["qualification"].astype(int)


        sub["clean_title"] = _clean_text_field(sub["title"])
        sub["clean_content"] = _clean_text_field(sub["content"])
        sub["clean_text"] = (sub["clean_title"] + " " + sub["clean_content"]).str.strip()


        if drop_short_reviews is not None and drop_short_reviews > 0:
            lens = sub["clean_text"].str.split().map(len)
            sub = sub[lens >= drop_short_reviews]


        if drop_duplicates:
            masks = []
            for txt in sub["clean_text"].astype(str):
                h = hash(txt)
                if h in seen:
                    masks.append(False)
                else:
                    seen.add(h)
                    masks.append(True)
            sub = sub[masks]

        cols = ["qualification","clean_title","clean_content","clean_text"] if keep_separate_fields \
               else ["qualification","clean_text"]

        for _, row in sub[cols].iterrows():
            buffer_rows.append(row.to_dict())
            if len(buffer_rows) >= n:
                df_preview = pd.DataFrame(buffer_rows)
                print(f"Primeras {n} instancias limpias:")
                print(df_preview.head(n))
                return df_preview

    df_preview = pd.DataFrame(buffer_rows)
    print(f"Se encontraron {len(df_preview)} filas válidas (menos de {n}).")
    print(df_preview)
    return df_preview


def build_clean_csv(
    path_in: str,
    path_out: str,
    chunksize: int = 50_000,
    keep_separate_fields: bool = True,
    drop_short_reviews: Optional[int] = 3,
    drop_duplicates: bool = True,
) -> None:

    first_chunk = True
    seen = set() 

    for chunk in pd.read_csv(
        path_in,
        header=None,
        names=["qualification", "title", "content"],
        chunksize=chunksize
    ):
        sub = chunk.dropna(subset=["qualification", "content"]).copy()
        sub["qualification"] = sub["qualification"].astype(int)


        sub["clean_title"] = _clean_text_field(sub["title"])
        sub["clean_content"] = _clean_text_field(sub["content"])
        sub["clean_text"] = (sub["clean_title"] + " " + sub["clean_content"]).str.strip()


        if drop_short_reviews is not None and drop_short_reviews > 0:
            lens = sub["clean_text"].str.split().map(len)
            sub = sub[lens >= drop_short_reviews]


        if drop_duplicates:
            mask_keep = []
            for txt in sub["clean_text"].astype(str):
                h = hash(txt)
                if h in seen:
                    mask_keep.append(False)
                else:
                    seen.add(h)
                    mask_keep.append(True)
            sub = sub[mask_keep]

        if keep_separate_fields:
            out_df = sub[["qualification", "clean_title", "clean_content", "clean_text"]]
        else:
            out_df = sub[["qualification", "clean_text"]]


        out_df.to_csv(
            path_out,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk
        )
        first_chunk = False

    print(f"[OK] CSV limpio guardado en: {path_out}")


def tfidf_on_one_chunk_from_clean(
    path_clean: str,
    chunksize: int = 50_000,
    max_rows: int = 200_000,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 100_000,
    min_df: int = 5,
    max_df: float = 0.9,
) :

    texts, labels = [], []
    rows_collected = 0


    usecols = ["qualification", "clean_text"]
    for chunk in pd.read_csv(
        path_clean,
        usecols=usecols,
        chunksize=chunksize
    ):
        sub = chunk.dropna(subset=["qualification", "clean_text"]).copy()
        sub["qualification"] = sub["qualification"].astype(int)
        sub["clean_text"] = sub["clean_text"].astype(str)

        texts.extend(sub["clean_text"].tolist())
        labels.extend(sub["qualification"].tolist())

        rows_collected += len(sub)
        if rows_collected >= max_rows:
            break

    print(f"[INFO] Muestra acumulada (limpia): {len(texts)} filas (hasta {max_rows})")

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=random_state
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1,2),
        min_df=min_df,
        max_df=max_df,
        dtype=np.float32,  
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf   = vectorizer.transform(X_val)

    print("[INFO] Shapes -> train:", X_train_tfidf.shape, " val:", X_val_tfidf.shape)
    print("[INFO] Ejemplo de 20 features:", vectorizer.get_feature_names_out()[:20])

    return vectorizer, X_train_tfidf, y_train, X_val_tfidf, y_val
