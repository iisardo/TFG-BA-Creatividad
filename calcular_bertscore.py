"""
Cálculo de BERTScore en dos modalidades:
1. Similitud semántica de cada texto con su prompt (alejamiento del estímulo).
2. Similitud intra-grupo entre textos del mismo origen (homogeneización).

Modelo: BERT multilingüe (bert-base-multilingual-cased)
Justificación: soporta español, modelo estándar de la librería bert-score.

Primera ejecución: descarga ~700 MB del modelo.
Ejecuciones posteriores: usa caché local.

Outputs:
- metricas_bertscore_vs_prompt.csv (similitud con el prompt)
- metricas_bertscore_intragrupo.csv (similitud intra-grupo, agregada)

Autor: Íñigo Isardo Manzanaro
Universidad Pontificia Comillas, 2026
"""

import os
import csv
import json
from pathlib import Path
from itertools import combinations

# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA_CORPUS = "corpus_codificado"
TABLA_MAESTRA = "tabla_maestra_descodificacion.xlsx"  # para clasificar origen
ARCHIVO_SALIDA_VS_PROMPT = "metricas_bertscore_vs_prompt.csv"
ARCHIVO_SALIDA_INTRAGRUPO = "metricas_bertscore_intragrupo.csv"

# Prompts (literales, deben coincidir con los enviados a humanos e IA)
PROMPT_A = "Escribe un microrrelato de entre 150 y 200 palabras que tenga como punto de partida esta idea: 'lo que no se dice también ocupa espacio'. El texto no tiene que explicar la frase; puede ignorarla, contradecirla o transformarla."
PROMPT_B = "Escribe un microrrelato de entre 150 y 200 palabras a partir de esta premisa: en este mundo, los objetos eligen a sus dueños y pueden abandonarlos cuando dejan de quererlos. El texto no tiene que justificar la premisa, solo habitarla."

MODELO_BERT = "bert-base-multilingual-cased"


# ============================================================
# EJECUCIÓN
# ============================================================

def main():
    print("=" * 60)
    print("CÁLCULO DE BERTSCORE - TFG ICADE Comillas")
    print("=" * 60)
    print(f"Modelo: {MODELO_BERT}")
    print(f"Corpus: {CARPETA_CORPUS}")
    print("=" * 60)
    
    try:
        from bert_score import score as bert_score
        import pandas as pd
    except ImportError:
        print("\n⚠️  ERROR: faltan librerías. Instala con:")
        print("    pip install bert-score transformers torch pandas openpyxl")
        return
    
    if not Path(CARPETA_CORPUS).exists():
        print(f"\n⚠️  ERROR: no se encuentra la carpeta '{CARPETA_CORPUS}'")
        return
    
    if not Path(TABLA_MAESTRA).exists():
        print(f"\n⚠️  ERROR: no se encuentra '{TABLA_MAESTRA}'")
        print(f"   Necesitamos la tabla maestra para clasificar el origen de cada texto.")
        return
    
    # Cargar tabla maestra
    df_maestra = pd.read_excel(TABLA_MAESTRA)
    
    # Cargar textos
    archivos = sorted([f for f in os.listdir(CARPETA_CORPUS) if f.endswith(".txt")])
    textos = {}
    for archivo in archivos:
        codigo = archivo.replace(".txt", "")
        with open(os.path.join(CARPETA_CORPUS, archivo), "r", encoding="utf-8") as f:
            textos[codigo] = f.read().strip()
    
    print(f"\n{len(textos)} textos cargados.")
    
    # ============================================================
    # PARTE 1: BERTScore vs Prompt
    # ============================================================
    
    print("\n" + "=" * 60)
    print("PARTE 1: similitud semántica con el prompt de origen")
    print("=" * 60)
    
    candidatos = []  # textos a evaluar
    referencias = []  # prompt correspondiente
    codigos_orden = []
    
    for _, fila in df_maestra.iterrows():
        codigo = fila["Código"]
        prompt_letra = fila["Prompt"]
        
        if codigo in textos:
            candidatos.append(textos[codigo])
            referencias.append(PROMPT_A if prompt_letra == "A" else PROMPT_B)
            codigos_orden.append(codigo)
    
    print(f"\nCalculando BERTScore para {len(candidatos)} textos...")
    print("(Primera ejecución descarga ~700 MB del modelo)")
    
    P, R, F1 = bert_score(
        candidatos,
        referencias,
        model_type=MODELO_BERT,
        lang="es",
        verbose=False
    )
    
    resultados_vs_prompt = []
    for i, codigo in enumerate(codigos_orden):
        resultados_vs_prompt.append({
            "codigo": codigo,
            "bertscore_precision": round(P[i].item(), 4),
            "bertscore_recall": round(R[i].item(), 4),
            "bertscore_f1": round(F1[i].item(), 4)
        })
        print(f"  {codigo}: F1 = {F1[i].item():.4f}")
    
    with open(ARCHIVO_SALIDA_VS_PROMPT, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=["codigo", "bertscore_precision", "bertscore_recall", "bertscore_f1"])
        escritor.writeheader()
        escritor.writerows(resultados_vs_prompt)
    
    print(f"\n✓ Guardado: {ARCHIVO_SALIDA_VS_PROMPT}")
    
    # ============================================================
    # PARTE 2: BERTScore intra-grupo
    # ============================================================
    
    print("\n" + "=" * 60)
    print("PARTE 2: similitud semántica intra-grupo")
    print("=" * 60)
    
    # Agrupar por origen+prompt
    grupos = {}
    for _, fila in df_maestra.iterrows():
        codigo = fila["Código"]
        if codigo not in textos:
            continue
        
        if fila["Origen real"] == "Humano":
            grupo_clave = f"Humano_{fila['Prompt']}"
        else:
            grupo_clave = f"{fila['Fuente (autor/modelo)']}_{fila['Prompt']}"
        
        if grupo_clave not in grupos:
            grupos[grupo_clave] = []
        grupos[grupo_clave].append(codigo)
    
    print("\nGrupos identificados:")
    for k, v in grupos.items():
        print(f"  {k}: {len(v)} textos")
    
    # Calcular similitud media intra-grupo (pairwise)
    print("\nCalculando similitudes intra-grupo (pairwise)...")
    
    resultados_intragrupo = []
    
    for grupo_clave, codigos in grupos.items():
        if len(codigos) < 2:
            continue
        
        # Generar todos los pares
        pares = list(combinations(codigos, 2))
        cands = [textos[a] for a, b in pares]
        refs = [textos[b] for a, b in pares]
        
        P, R, F1 = bert_score(
            cands,
            refs,
            model_type=MODELO_BERT,
            lang="es",
            verbose=False
        )
        
        media_f1 = F1.mean().item()
        std_f1 = F1.std().item()
        
        resultados_intragrupo.append({
            "grupo": grupo_clave,
            "n_textos": len(codigos),
            "n_pares": len(pares),
            "bertscore_f1_media": round(media_f1, 4),
            "bertscore_f1_std": round(std_f1, 4)
        })
        
        print(f"  {grupo_clave}: F1 medio = {media_f1:.4f} (n={len(pares)} pares)")
    
    with open(ARCHIVO_SALIDA_INTRAGRUPO, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=["grupo", "n_textos", "n_pares", "bertscore_f1_media", "bertscore_f1_std"])
        escritor.writeheader()
        escritor.writerows(resultados_intragrupo)
    
    print(f"\n✓ Guardado: {ARCHIVO_SALIDA_INTRAGRUPO}")
    print("\n" + "=" * 60)
    print("CÁLCULO COMPLETO")
    print("=" * 60)


if __name__ == "__main__":
    main()
