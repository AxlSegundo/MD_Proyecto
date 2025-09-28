from Archivos.Visual.visual_content import visualize_content_stats

PATH = "Proyecto_MD/Data/train.csv"

if __name__ == "__main__":
    results = visualize_content_stats(
        path=PATH,
        chunksize=50_000,
        top_k_content=20,
        top_k_title=15,
        show_head=True,
        do_plots=True,
    )

    # Ejemplo de acceso a resultados desde main
    print("\nResumen rápido desde main.py:")
    print("Clases:", results["class_counts"].to_dict())
    print("Longitud promedio:", results["mean_lengths"].to_dict())
    print("Top pos (contenido) [5]:", results["top_pos_content"][:5])
    print("Top neg (contenido) [5]:", results["top_neg_content"][:5])
