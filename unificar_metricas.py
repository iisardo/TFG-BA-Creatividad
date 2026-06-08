"""
Unificación de las tres métricas en un único CSV.

Combina los outputs de:
- metricas_mtld.csv
- metricas_perplexity.csv
- metricas_bertscore_vs_prompt.csv

Con la información de la tabla maestra (origen, fuente, prompt).

Output: metricas_completas.csv

Autor: Íñigo Isardo Manzanaro
Universidad Pontificia Comillas, 2026
"""

import pandas as pd
from pathlib import Path


def main():
    print("=" * 60)
    print("UNIFICACIÓN DE MÉTRICAS - TFG ICADE Comillas")
    print("=" * 60)
    
    archivos_necesarios = [
        "tabla_maestra_descodificacion.xlsx",
        "metricas_mtld.csv",
        "metricas_perplexity.csv",
        "metricas_bertscore_vs_prompt.csv"
    ]
    
    faltantes = [f for f in archivos_necesarios if not Path(f).exists()]
    if faltantes:
        print("\n⚠️  Faltan archivos:")
        for f in faltantes:
            print(f"   - {f}")
        print("\nEjecuta primero los scripts de cálculo correspondientes.")
        return
    
    # Cargar todos los archivos
    df_maestra = pd.read_excel("tabla_maestra_descodificacion.xlsx")
    df_mtld = pd.read_csv("metricas_mtld.csv")
    df_perp = pd.read_csv("metricas_perplexity.csv")
    df_bert = pd.read_csv("metricas_bertscore_vs_prompt.csv")
    
    # Renombrar columna 'Código' a 'codigo' para merge
    df_maestra = df_maestra.rename(columns={
        "Código": "codigo",
        "Origen real": "origen",
        "Fuente (autor/modelo)": "fuente",
        "Prompt": "prompt",
        "Tipo prompt": "tipo_prompt",
        "Nº palabras": "n_palabras"
    })
    
    # Merge sucesivo
    df = df_maestra[["codigo", "origen", "fuente", "prompt", "tipo_prompt", "n_palabras"]]
    df = df.merge(df_mtld[["codigo", "mtld"]], on="codigo", how="left")
    df = df.merge(df_perp[["codigo", "perplexity"]], on="codigo", how="left")
    df = df.merge(df_bert[["codigo", "bertscore_f1"]], on="codigo", how="left")
    df = df.rename(columns={"bertscore_f1": "bertscore_vs_prompt"})
    
    df = df.sort_values("codigo").reset_index(drop=True)
    
    # Guardar
    df.to_csv("metricas_completas.csv", index=False, encoding="utf-8")
    df.to_excel("metricas_completas.xlsx", index=False)
    
    print(f"\n✓ {len(df)} textos unificados")
    print(f"✓ Guardado: metricas_completas.csv")
    print(f"✓ Guardado: metricas_completas.xlsx")
    
    # Resumen estadístico por origen
    print("\n" + "=" * 60)
    print("RESUMEN ESTADÍSTICO POR ORIGEN")
    print("=" * 60)
    resumen = df.groupby("origen").agg({
        "mtld": ["mean", "std"],
        "perplexity": ["mean", "std"],
        "bertscore_vs_prompt": ["mean", "std"]
    }).round(3)
    print(resumen.to_string())
    
    print("\n" + "=" * 60)
    print("RESUMEN ESTADÍSTICO POR FUENTE")
    print("=" * 60)
    resumen_fuente = df.groupby("fuente").agg({
        "mtld": "mean",
        "perplexity": "mean",
        "bertscore_vs_prompt": "mean"
    }).round(3)
    print(resumen_fuente.to_string())


if __name__ == "__main__":
    main()
