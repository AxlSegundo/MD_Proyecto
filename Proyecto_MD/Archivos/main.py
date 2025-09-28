import pandas as pd

from Archivos.Visual.visual_content import visualize_content_stats
from Archivos.Preprocesamiento.preprocessing import (
    preview_clean_sample,
    build_clean_csv,
    tfidf_on_one_chunk_from_clean,
)

PATH = "Proyecto_MD/Data/train.csv"
PATH_CLEAN = "Proyecto_MD/Data/train_clean.csv"

if __name__ == "__main__":

    print("\n=== Visualizaciones EDA (CSV crudo) ===")
    _ = visualize_content_stats(
        path=PATH,
        chunksize=50_000,
        top_k_content=20,
        top_k_title=15,
        show_head=True,
        do_plots=True,
    )

    print("\n=== Preview de preprocesamiento (10 filas, en memoria) ===")
    _ = preview_clean_sample(
        path_in=PATH,
        n=10,
        chunksize=50_000,
        keep_separate_fields=True,
        drop_short_reviews=3,
        drop_duplicates=True
    )


    print("\n=== Construyendo CSV limpio (guardado en disco) ===")
    build_clean_csv(
        path_in=PATH,
        path_out=PATH_CLEAN,
        chunksize=50_000,
        keep_separate_fields=True,  
        drop_short_reviews=3,
        drop_duplicates=True
    )


    print("\n=== Primeras 10 filas del CSV limpio guardado ===")
    df_clean_head = pd.read_csv(PATH_CLEAN, nrows=10)
    print(df_clean_head)


    print("\n=== Prueba TF-IDF con CSV limpio ===")
    vec, Xtr, ytr, Xva, yva = tfidf_on_one_chunk_from_clean(
        path_clean=PATH_CLEAN,
        chunksize=50_000,
        max_rows=200_000,
        test_size=0.2,
        random_state=42,
        max_features=100_000,
        min_df=5,
        max_df=0.9,
    )

"""
    print("\n=== Preview del dataset TF-IDF (10 filas x 20 features) ===")
    n_rows_preview = min(10, Xtr.shape[0])
    n_feats_preview = min(20, Xtr.shape[1])

    # Extraer solo el sub-bloque necesario para no convertir toda la matriz a densa
    Xtr_csc = Xtr[:n_rows_preview, :].tocsc()[:, :n_feats_preview]
    Xtr_array_small = Xtr_csc.toarray()

    ytr_sample = ytr[:n_rows_preview]
    feats_sample = vec.get_feature_names_out()[:n_feats_preview]

    df_preview = pd.DataFrame(Xtr_array_small, columns=feats_sample)
    df_preview.insert(0, "qualification", ytr_sample)
    print(df_preview)
"""