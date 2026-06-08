"""
Cálculo de Perplexity para cada texto del corpus.

Modelo evaluador: GPT-2 español (DeepESP/gpt2-spanish)
Justificación: modelo independiente de los evaluados, entrenado en español.

Primera ejecución: descarga ~500 MB del modelo (solo la primera vez).
Ejecuciones posteriores: usa la caché local (rápido).

Output: metricas_perplexity.csv con código y perplexity por texto.

Autor: Íñigo Isardo Manzanaro
Universidad Pontificia Comillas, 2026
"""

import os
import csv
import math
from pathlib import Path

# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA_CORPUS = "corpus_codificado"
ARCHIVO_SALIDA = "metricas_perplexity.csv"

# Modelo evaluador (GPT-2 entrenado en español)
MODELO_NOMBRE = "DeepESP/gpt2-spanish"


# ============================================================
# EJECUCIÓN
# ============================================================

def main():
    print("=" * 60)
    print("CÁLCULO DE PERPLEXITY - TFG ICADE Comillas")
    print("=" * 60)
    print(f"Modelo evaluador: {MODELO_NOMBRE}")
    print(f"Carpeta de corpus: {CARPETA_CORPUS}")
    print("=" * 60)
    
    # Importaciones (aquí para que el script muestre el header rápido)
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("\n⚠️  ERROR: faltan librerías. Instala con:")
        print("    pip install transformers torch")
        return
    
    if not Path(CARPETA_CORPUS).exists():
        print(f"\n⚠️  ERROR: no se encuentra la carpeta '{CARPETA_CORPUS}'")
        return
    
    print("\nCargando modelo... (primera vez tarda ~2 min por descarga, luego segundos)")
    
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODELO_NOMBRE)
        model = GPT2LMHeadModel.from_pretrained(MODELO_NOMBRE)
        model.eval()
    except Exception as e:
        print(f"\n⚠️  ERROR al cargar modelo: {e}")
        return
    
    # Detectar GPU si está disponible (acelera mucho)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Dispositivo: {device.upper()}")
    print()
    
    archivos = sorted([f for f in os.listdir(CARPETA_CORPUS) if f.endswith(".txt")])
    print(f"Procesando {len(archivos)} textos...")
    print()
    
    resultados = []
    
    for archivo in archivos:
        ruta = os.path.join(CARPETA_CORPUS, archivo)
        codigo = archivo.replace(".txt", "")
        
        with open(ruta, "r", encoding="utf-8") as f:
            texto = f.read().strip()
        
        # Tokenizar
        encodings = tokenizer(texto, return_tensors="pt")
        input_ids = encodings.input_ids.to(device)
        
        # Calcular log-likelihood
        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss  # cross-entropy loss promediada
        
        # Perplexity = exp(loss)
        perplexity = math.exp(loss.item())
        
        n_tokens = input_ids.size(1)
        print(f"  {codigo}: Perplexity = {perplexity:.2f} ({n_tokens} tokens)")
        
        resultados.append({
            "codigo": codigo,
            "n_tokens_gpt2": n_tokens,
            "perplexity": round(perplexity, 3)
        })
    
    # Guardar CSV
    with open(ARCHIVO_SALIDA, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=["codigo", "n_tokens_gpt2", "perplexity"])
        escritor.writeheader()
        escritor.writerows(resultados)
    
    print()
    print("=" * 60)
    print(f"✓ Resultados guardados en: {ARCHIVO_SALIDA}")
    print("=" * 60)


if __name__ == "__main__":
    main()
