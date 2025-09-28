import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from typing import Dict, Any, List, Tuple

# Importa tus utilidades existentes
# Asegúrate de que esta ruta sea correcta en tu proyecto
from Archivos.Preprocesamiento.preprocessing import clean_tokenize, plot_top


def visualize_content_stats(
    path: str,
    chunksize: int = 50_000,
    top_k_content: int = 20,
    top_k_title: int = 15,
    show_head: bool = True,
    do_plots: bool = True,
) -> Dict[str, Any]:
    """
    Lee el CSV de Amazon Reviews, muestra/guarda visualizaciones básicas de EDA
    y calcula las palabras más frecuentes por clase (contenido y títulos) en streaming.

    Parameters
    ----------
    path : str
        Ruta al CSV (por ejemplo "Proyecto_MD/Data/train.csv").
    chunksize : int
        Tamaño de lote para lectura por partes (streaming).
    top_k_content : int
        Top-K de palabras a reportar para contenido.
    top_k_title : int
        Top-K de palabras a reportar para títulos.
    show_head : bool
        Si True, imprime las primeras 10 filas y metadatos.
    do_plots : bool
        Si True, muestra las gráficas.

    Returns
    -------
    Dict[str, Any]
        Diccionario con resultados clave del EDA:
        {
          "class_counts": pd.Series,
          "mean_lengths": pd.Series,
          "top_pos_content": List[Tuple[str,int]],
          "top_neg_content": List[Tuple[str,int]],
          "top_pos_title": List[Tuple[str,int]],
          "top_neg_title": List[Tuple[str,int]],
        }
    """

    # ====== Lectura inicial (pequeña) para EDA básico ======
    df = pd.read_csv(path, header=None)
    df.columns = ["qualification", "title", "content"]

    if show_head:
        print("Primeras 10 filas del dataset:")
        print(df.head(10))
        print("\nNúmero de columnas:", len(df.columns))
        print("Nombres de las columnas:", df.columns.tolist())

    # Distribución de clases
    class_counts = df["qualification"].value_counts()
    print("\nDistribución de clases (conteo rápido con lectura inicial):")
    print(class_counts)

    if do_plots:
        plt.figure(figsize=(6, 4))
        sns.countplot(x="qualification", data=df)
        plt.title("Distribución de reseñas por clase (qualification)")
        plt.xlabel("Clase (1 = Negativo, 2 = Positivo)")
        plt.ylabel("Cantidad de reseñas")
        plt.tight_layout()
        plt.show()

    # Longitud de reseñas (conteo de palabras)
    df["review_length"] = df["content"].apply(lambda x: len(str(x).split()))

    if do_plots:
        plt.figure(figsize=(7, 4))
        sns.histplot(df, x="review_length", bins=50, hue="qualification", log_scale=True)
        plt.title("Distribución de la longitud de las reseñas")
        plt.xlabel("Longitud de la reseña (número de palabras)")
        plt.ylabel("Cantidad de reseñas")
        plt.tight_layout()
        plt.show()

    mean_lengths = df.groupby("qualification")["review_length"].mean()
    print("\nLongitud promedio de reseñas por clase:")
    print(mean_lengths)

    # ====== Streaming para frecuencias (contenido) ======
    pos_counts_content: Counter = Counter()
    neg_counts_content: Counter = Counter()

    for chunk in pd.read_csv(
        path,
        header=None,
        names=["qualification", "title", "content"],
        chunksize=chunksize,
    ):
        sub = chunk.dropna(subset=["qualification", "content"])
        sub["qualification"] = sub["qualification"].astype(int)

        sub["tokens"] = sub["content"].map(clean_tokenize)

        pos_tokens = (tok for toks in sub.loc[sub["qualification"] == 2, "tokens"] for tok in toks)
        neg_tokens = (tok for toks in sub.loc[sub["qualification"] == 1, "tokens"] for tok in toks)

        pos_counts_content.update(pos_tokens)
        neg_counts_content.update(neg_tokens)

    top_pos_content: List[Tuple[str, int]] = pos_counts_content.most_common(top_k_content)
    top_neg_content: List[Tuple[str, int]] = neg_counts_content.most_common(top_k_content)

    print("\nTop {} (contenido) POSITIVAS:".format(top_k_content), top_pos_content)
    print("Top {} (contenido) NEGATIVAS:".format(top_k_content), top_neg_content)

    # ====== Streaming para frecuencias (títulos) ======
    pos_counts_title: Counter = Counter()
    neg_counts_title: Counter = Counter()

    for chunk in pd.read_csv(
        path,
        header=None,
        names=["qualification", "title", "content"],
        chunksize=chunksize,
    ):
        sub = chunk.dropna(subset=["qualification", "title"])
        sub["qualification"] = sub["qualification"].astype(int)

        sub["title_tokens"] = sub["title"].map(clean_tokenize)

        pos_tokens_t = (tok for toks in sub.loc[sub["qualification"] == 2, "title_tokens"] for tok in toks)
        neg_tokens_t = (tok for toks in sub.loc[sub["qualification"] == 1, "title_tokens"] for tok in toks)

        pos_counts_title.update(pos_tokens_t)
        neg_counts_title.update(neg_tokens_t)

    top_pos_title: List[Tuple[str, int]] = pos_counts_title.most_common(top_k_title)
    top_neg_title: List[Tuple[str, int]] = neg_counts_title.most_common(top_k_title)

    print("\nTop {} (títulos) POSITIVAS:".format(top_k_title), top_pos_title)
    print("Top {} (títulos) NEGATIVAS:".format(top_k_title), top_neg_title)

    # Gráficas de Top words (usa tu helper plot_top)
    if do_plots:
        plot_top(top_pos_title, "Títulos – Top {} palabras (Positivas)".format(top_k_title))
        plot_top(top_neg_title, "Títulos – Top {} palabras (Negativas)".format(top_k_title))

    return {
        "class_counts": class_counts,
        "mean_lengths": mean_lengths,
        "top_pos_content": top_pos_content,
        "top_neg_content": top_neg_content,
        "top_pos_title": top_pos_title,
        "top_neg_title": top_neg_title,
    }
