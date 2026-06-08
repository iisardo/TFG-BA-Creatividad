"""
Cálculo de MTLD (Measure of Textual Lexical Diversity)
McCarthy & Jarvis (2010)

Calcula el MTLD para cada texto del corpus codificado.
No requiere modelos preentrenados (cálculo puramente estadístico).

Output: metricas_mtld.csv con código y valor MTLD por texto.

Autor: Íñigo Isardo Manzanaro
Universidad Pontificia Comillas, 2026
"""

import os
import csv
import re
from pathlib import Path

# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA_CORPUS = "corpus_codificado"  # carpeta con T01.txt ... T32.txt
ARCHIVO_SALIDA = "metricas_mtld.csv"

# Umbral estándar de McCarthy & Jarvis (2010)
UMBRAL_TTR = 0.72


# ============================================================
# FUNCIONES
# ============================================================

def tokenizar(texto):
    """
    Tokenización simple: palabras en minúsculas, sin puntuación.
    No lematiza ni elimina stopwords (decisión metodológica).
    """
    # Convertir a minúsculas
    texto = texto.lower()
    # Sustituir signos de puntuación por espacios
    texto = re.sub(r"[^\wáéíóúñü\s]", " ", texto)
    # Tokenizar por espacios
    tokens = texto.split()
    return tokens


def mtld_calc(tokens, umbral=UMBRAL_TTR):
    """
    Implementación de MTLD según McCarthy & Jarvis (2010).
    Recorre los tokens y mide la longitud media de los segmentos
    en los que la razón tipo-ocurrencia se mantiene por encima del umbral.
    """
    if len(tokens) < 50:
        # MTLD necesita un mínimo razonable de tokens para ser fiable
        return None
    
    def mtld_pase(secuencia):
        factores = 0
        tipos = set()
        tokens_acum = 0
        
        for token in secuencia:
            tipos.add(token)
            tokens_acum += 1
            ttr = len(tipos) / tokens_acum
            
            if ttr <= umbral:
                factores += 1
                tipos = set()
                tokens_acum = 0
        
        # Factor parcial al final (proporcional)
        if tokens_acum > 0:
            ttr_final = len(tipos) / tokens_acum if tokens_acum > 0 else 1
            factor_parcial = (1 - ttr_final) / (1 - umbral)
            factores += factor_parcial
        
        if factores == 0:
            return len(secuencia)
        return len(secuencia) / factores
    
    # MTLD bidireccional: media del cálculo forward y backward
    mtld_forward = mtld_pase(tokens)
    mtld_backward = mtld_pase(list(reversed(tokens)))
    
    return (mtld_forward + mtld_backward) / 2


# ============================================================
# EJECUCIÓN
# ============================================================

def main():
    print("=" * 60)
    print("CÁLCULO DE MTLD - TFG ICADE Comillas")
    print("=" * 60)
    print(f"Umbral TTR: {UMBRAL_TTR}")
    print(f"Carpeta de corpus: {CARPETA_CORPUS}")
    print("=" * 60)
    
    if not Path(CARPETA_CORPUS).exists():
        print(f"⚠️  ERROR: no se encuentra la carpeta '{CARPETA_CORPUS}'")
        print(f"   Asegúrate de tener los 32 textos (T01.txt - T32.txt)")
        print(f"   en una carpeta llamada '{CARPETA_CORPUS}' en el directorio actual.")
        return
    
    archivos = sorted([f for f in os.listdir(CARPETA_CORPUS) if f.endswith(".txt")])
    
    if len(archivos) == 0:
        print(f"⚠️  No se encontraron archivos .txt en {CARPETA_CORPUS}")
        return
    
    print(f"\nProcesando {len(archivos)} textos...")
    print()
    
    resultados = []
    
    for archivo in archivos:
        ruta = os.path.join(CARPETA_CORPUS, archivo)
        codigo = archivo.replace(".txt", "")
        
        with open(ruta, "r", encoding="utf-8") as f:
            texto = f.read()
        
        tokens = tokenizar(texto)
        mtld = mtld_calc(tokens)
        
        if mtld is not None:
            print(f"  {codigo}: MTLD = {mtld:.2f} ({len(tokens)} tokens)")
            resultados.append({
                "codigo": codigo,
                "n_tokens": len(tokens),
                "mtld": round(mtld, 3)
            })
        else:
            print(f"  {codigo}: insuficientes tokens para MTLD fiable")
            resultados.append({
                "codigo": codigo,
                "n_tokens": len(tokens),
                "mtld": None
            })
    
    # Guardar CSV
    with open(ARCHIVO_SALIDA, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=["codigo", "n_tokens", "mtld"])
        escritor.writeheader()
        escritor.writerows(resultados)
    
    print()
    print("=" * 60)
    print(f"✓ Resultados guardados en: {ARCHIVO_SALIDA}")
    print("=" * 60)


if __name__ == "__main__":
    main()
