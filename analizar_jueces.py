"""
Análisis completo de respuestas de jueces — TFG ICADE Comillas
Autor: Íñigo Isardo Manzanaro

Procesa los 6 archivos CSV de Google Forms (3 versiones × 2 sesiones),
unifica las respuestas en una tabla larga (long format), calcula:
- ICC inter-jueces por dimensión
- Estadísticas descriptivas por origen, prompt, modelo
- Tests Mann-Whitney humano vs IA
- Correlaciones entre métricas automáticas y valoraciones humanas
- Análisis de la pregunta de procedencia

Outputs:
- respuestas_jueces_long.csv: tabla larga con todas las puntuaciones
- analisis_completo.xlsx: hoja por cada análisis
"""

import pandas as pd
import numpy as np
import json
from scipy import stats
from pathlib import Path

# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA_RESPUESTAS = "."  # ajusta si están en otra carpeta
TABLA_MAESTRA = "tabla_maestra_descodificacion.xlsx"
METRICAS_AUTO = "metricas_completas.xlsx"
ASIGNACION_SESIONES = "asignacion_sesiones.json"

# Archivos esperados (6 CSV: 3 versiones × 2 sesiones)
ARCHIVOS_S1 = {
    "A": "Evaluación_de_microrrelatos___Sesión_1___Versión_A.csv",
    "B": "Evaluación_de_microrrelatos___Sesión_1___Versión_B.csv",
    "C": "Evaluación_de_microrrelatos___Sesión_1___Versión_C.csv",
}
ARCHIVOS_S2 = {
    "A": "Evaluación_de_microrrelatos___Sesión_2___Versión_A.csv",
    "B": "Evaluación_de_microrrelatos___Sesión_2___Versión_B.csv",
    "C": "Evaluación_de_microrrelatos___Sesión_2___Versión_C.csv",
}

# Mapeo de columnas de cada texto (orden dentro de cada bloque de 6)
DIMENSIONES = ["originalidad", "autenticidad_emocional", "capacidad_sorpresa", "calidad_global"]
COL_PROCEDENCIA = "procedencia_percibida"
COL_COMENTARIO = "comentario"


# ============================================================
# CARGA DE CONFIGURACIÓN
# ============================================================

def cargar_asignacion_sesiones():
    """
    Carga el orden de textos por versión y sesión.
    Internamente la asignación se guardó como X/Y/Z, pero al usuario
    se le presentaron como A/B/C. Aplicamos el mapeo.
    """
    with open(ASIGNACION_SESIONES, "r", encoding="utf-8") as f:
        asignacion = json.load(f)
    
    mapeo_versiones = {"X": "A", "Y": "B", "Z": "C"}
    
    for sesion_key in ["ordenes_s1", "ordenes_s2"]:
        if sesion_key in asignacion:
            original = asignacion[sesion_key]
            renombrado = {mapeo_versiones[k]: v for k, v in original.items() if k in mapeo_versiones}
            asignacion[sesion_key] = renombrado
    
    return asignacion


def cargar_tabla_maestra():
    """Carga la tabla maestra de descodificación."""
    df = pd.read_excel(TABLA_MAESTRA)
    df = df.rename(columns={
        "Código": "codigo",
        "Origen real": "origen",
        "Fuente (autor/modelo)": "fuente",
        "Prompt": "prompt",
        "Tipo prompt": "tipo_prompt",
        "Nº palabras": "n_palabras"
    })
    return df


# ============================================================
# PROCESAMIENTO DE CADA CSV
# ============================================================

def procesar_csv(ruta_csv, version, sesion, orden_textos):
    """
    Procesa un CSV de Google Forms y devuelve una tabla larga:
    una fila por (juez, texto, dimensión).
    """
    df = pd.read_csv(ruta_csv)
    
    if df.empty:
        print(f"  ⚠️  Archivo vacío: {ruta_csv}")
        return pd.DataFrame()
    
    # Identificar columnas estructurales
    # Las primeras 8 columnas son datos del juez
    col_timestamp = df.columns[0]
    col_consent = df.columns[1]
    col_codigo_juez = df.columns[2]
    col_edad = df.columns[3]
    col_genero = df.columns[4]
    col_estudios = df.columns[5]
    col_freq_literatura = df.columns[6]
    col_exp_ia = df.columns[7]
    
    # A partir de columna 8, bloques de 6 columnas por texto
    # Las dimensiones: Original, Auten, Sorpresa, Calidad, Procedencia, Comentario
    
    filas_long = []
    
    for idx, row in df.iterrows():
        codigo_juez = row[col_codigo_juez]
        
        for i_texto, codigo_texto in enumerate(orden_textos):
            base_col = 8 + i_texto * 6  # columna inicial de este bloque
            
            try:
                originalidad = row.iloc[base_col]
                autenticidad = row.iloc[base_col + 1]
                sorpresa = row.iloc[base_col + 2]
                calidad = row.iloc[base_col + 3]
                procedencia = row.iloc[base_col + 4]
                comentario = row.iloc[base_col + 5]
            except IndexError:
                # Texto no respondido aún
                continue
            
            # Si todo está vacío, saltar
            if pd.isna(originalidad) and pd.isna(autenticidad):
                continue
            
            filas_long.append({
                "juez_codigo": codigo_juez,
                "juez_edad": row[col_edad],
                "juez_genero": row[col_genero],
                "juez_estudios": row[col_estudios],
                "juez_freq_literatura": row[col_freq_literatura],
                "juez_exp_ia": row[col_exp_ia],
                "sesion": sesion,
                "version": version,
                "texto_codigo": codigo_texto,
                "originalidad": originalidad,
                "autenticidad_emocional": autenticidad,
                "capacidad_sorpresa": sorpresa,
                "calidad_global": calidad,
                "procedencia_percibida": procedencia,
                "comentario": comentario,
                "timestamp": row[col_timestamp]
            })
    
    return pd.DataFrame(filas_long)


# ============================================================
# CÁLCULO DE ICC (FIABILIDAD INTER-JUECES)
# ============================================================

def calcular_icc(df_long, dimension):
    """
    Calcula el ICC(2,k) - Two-way random effects, average measures, absolute agreement.
    
    Devuelve el ICC para una dimensión específica.
    """
    # Construir matriz textos × jueces
    pivot = df_long.pivot_table(
        index="texto_codigo",
        columns="juez_codigo",
        values=dimension,
        aggfunc="mean"
    )
    
    # Eliminar filas (textos) con NaN si los hay
    pivot_clean = pivot.dropna()
    
    if pivot_clean.shape[1] < 2:
        return None
    
    # ICC(2,k) basado en ANOVA two-way
    # Convertir a matrix numérica
    M = pivot_clean.values.astype(float)
    n = M.shape[0]  # n textos
    k = M.shape[1]  # k jueces
    
    if n < 2:
        return None
    
    # Mean squares
    mean_overall = M.mean()
    mean_rows = M.mean(axis=1)  # media por texto
    mean_cols = M.mean(axis=0)  # media por juez
    
    # SS Between (texts)
    SSB = k * np.sum((mean_rows - mean_overall) ** 2)
    # SS Within (jueces y residual)
    SSW = np.sum((M - mean_rows[:, np.newaxis]) ** 2)
    # SS Cols (jueces)
    SSC = n * np.sum((mean_cols - mean_overall) ** 2)
    # SS Error
    SSE = SSW - SSC
    
    MSB = SSB / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    
    # ICC(2,k) - average measures, absolute agreement
    icc_2k = (MSB - MSE) / (MSB + (MSC - MSE) / n)
    
    return {
        "dimension": dimension,
        "n_textos": n,
        "n_jueces": k,
        "ICC_2k": round(icc_2k, 4)
    }


# ============================================================
# ANÁLISIS PRINCIPALES
# ============================================================

def descriptivos_por_origen(df_textos):
    """Resumen estadístico por origen (humano vs IA)."""
    resumen = df_textos.groupby("origen")[DIMENSIONES].agg(["mean", "std", "median"]).round(3)
    return resumen


def descriptivos_por_fuente(df_textos):
    """Resumen estadístico por fuente (cada modelo + humanos)."""
    resumen = df_textos.groupby("fuente")[DIMENSIONES].agg(["mean", "std"]).round(3)
    return resumen


def descriptivos_por_prompt(df_textos):
    """Resumen estadístico por prompt × origen."""
    resumen = df_textos.groupby(["origen", "prompt"])[DIMENSIONES].agg(["mean", "std"]).round(3)
    return resumen


def tests_humano_vs_ia(df_textos):
    """Mann-Whitney humano vs IA para cada dimensión."""
    resultados = []
    
    h = df_textos[df_textos["origen"] == "Humano"]
    i = df_textos[df_textos["origen"] == "IA"]
    
    for dim in DIMENSIONES:
        h_vals = h[dim].dropna().values
        i_vals = i[dim].dropna().values
        
        if len(h_vals) < 2 or len(i_vals) < 2:
            continue
        
        u_stat, p_value = stats.mannwhitneyu(h_vals, i_vals, alternative="two-sided")
        pooled_std = np.sqrt((np.var(h_vals, ddof=1) + np.var(i_vals, ddof=1)) / 2)
        cohens_d = (np.mean(h_vals) - np.mean(i_vals)) / pooled_std if pooled_std > 0 else 0
        
        resultados.append({
            "dimension": dim,
            "humano_media": round(np.mean(h_vals), 3),
            "humano_sd": round(np.std(h_vals, ddof=1), 3),
            "ia_media": round(np.mean(i_vals), 3),
            "ia_sd": round(np.std(i_vals, ddof=1), 3),
            "diferencia": round(np.mean(h_vals) - np.mean(i_vals), 3),
            "U": round(u_stat, 2),
            "p_value": round(p_value, 4),
            "significativo_05": p_value < 0.05,
            "cohens_d": round(cohens_d, 3)
        })
    
    return pd.DataFrame(resultados)


def correlaciones_metricas_jueces(df_textos):
    """Correlación entre métricas automáticas y valoraciones de jueces (H3)."""
    resultados = []
    metricas_auto = ["mtld", "perplexity", "bertscore_vs_prompt"]
    
    for dim in DIMENSIONES:
        for met in metricas_auto:
            if met not in df_textos.columns or dim not in df_textos.columns:
                continue
            valid = df_textos[[met, dim]].dropna()
            if len(valid) < 3:
                continue
            
            r_pearson, p_pearson = stats.pearsonr(valid[met], valid[dim])
            r_spearman, p_spearman = stats.spearmanr(valid[met], valid[dim])
            
            resultados.append({
                "dimension_juez": dim,
                "metrica_auto": met,
                "n": len(valid),
                "pearson_r": round(r_pearson, 3),
                "pearson_p": round(p_pearson, 4),
                "spearman_r": round(r_spearman, 3),
                "spearman_p": round(p_spearman, 4)
            })
    
    return pd.DataFrame(resultados)


def analisis_procedencia(df_long, tabla_maestra):
    """Analiza la pregunta dicotómica sobre procedencia percibida."""
    # Cruzar con la tabla maestra
    df_proc = df_long.merge(
        tabla_maestra[["codigo", "origen"]],
        left_on="texto_codigo",
        right_on="codigo",
        how="left"
    )
    
    # Normalizar respuestas de procedencia
    # Buscar 'humano' o 'IA' o 'no puedo' en la respuesta
    def normalizar(resp):
        if pd.isna(resp):
            return None
        r = str(resp).lower()
        if "humano" in r:
            return "Humano"
        elif "ia" in r or "artificial" in r:
            return "IA"
        elif "no puedo" in r or "no se" in r:
            return "Indeterminado"
        return None
    
    df_proc["procedencia_norm"] = df_proc["procedencia_percibida"].apply(normalizar)
    
    # Tasa de acierto: cuando la procedencia percibida = origen real
    df_proc["acierto"] = df_proc["procedencia_norm"] == df_proc["origen"]
    
    # Aciertos solo cuando hay opinión (excluir "Indeterminado")
    df_def = df_proc[df_proc["procedencia_norm"].isin(["Humano", "IA"])]
    
    resumen_general = pd.DataFrame([{
        "n_total_respuestas": len(df_proc),
        "n_respuestas_definidas": len(df_def),
        "n_indeterminados": (df_proc["procedencia_norm"] == "Indeterminado").sum(),
        "tasa_acierto_global": round(df_def["acierto"].mean(), 4) if len(df_def) > 0 else None
    }])
    
    # Matriz de confusión
    if len(df_def) > 0:
        matriz_conf = pd.crosstab(df_def["origen"], df_def["procedencia_norm"])
    else:
        matriz_conf = pd.DataFrame()
    
    return resumen_general, matriz_conf


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():
    print("=" * 80)
    print("ANÁLISIS DE RESPUESTAS DE JUECES — TFG ICADE Comillas")
    print("=" * 80)
    
    # ---------- Cargar configuración ----------
    print("\n[1/5] Cargando configuración...")
    asignacion = cargar_asignacion_sesiones()
    tabla_maestra = cargar_tabla_maestra()
    print(f"  ✓ Tabla maestra cargada ({len(tabla_maestra)} textos)")
    
    # ---------- Procesar todos los CSV ----------
    print("\n[2/5] Procesando CSVs de respuestas...")
    
    todos_dfs = []
    
    for sesion, archivos in [(1, ARCHIVOS_S1), (2, ARCHIVOS_S2)]:
        ordenes_sesion = asignacion[f"ordenes_s{sesion}"]
        
        for version, archivo in archivos.items():
            ruta = Path(CARPETA_RESPUESTAS) / archivo
            if not ruta.exists():
                print(f"  ⚠️  No encontrado: {archivo} (omitido)")
                continue
            
            orden = ordenes_sesion[version]
            df_v = procesar_csv(ruta, version, sesion, orden)
            
            if not df_v.empty:
                todos_dfs.append(df_v)
                n_jueces = df_v["juez_codigo"].nunique()
                print(f"  ✓ S{sesion} Versión {version}: {len(df_v)} respuestas de {n_jueces} jueces")
    
    if not todos_dfs:
        print("\n⚠️  No se han procesado respuestas. Verifica los archivos CSV.")
        return
    
    df_long = pd.concat(todos_dfs, ignore_index=True)
    
    # Convertir columnas Likert a numéricas
    for dim in DIMENSIONES:
        df_long[dim] = pd.to_numeric(df_long[dim], errors="coerce")
    
    print(f"\n  Total de respuestas individuales: {len(df_long)}")
    print(f"  Jueces únicos: {df_long['juez_codigo'].nunique()}")
    print(f"  Textos únicos: {df_long['texto_codigo'].nunique()}")
    
    # ---------- Calcular ICC ----------
    print("\n[3/5] Calculando ICC inter-jueces...")
    icc_resultados = []
    for dim in DIMENSIONES:
        icc = calcular_icc(df_long, dim)
        if icc:
            icc_resultados.append(icc)
            print(f"  {dim}: ICC(2,k) = {icc['ICC_2k']} (n_textos={icc['n_textos']}, n_jueces={icc['n_jueces']})")
    
    df_icc = pd.DataFrame(icc_resultados)
    
    # ---------- Agregar por texto ----------
    print("\n[4/5] Agregando puntuaciones por texto...")
    
    # Media de cada dimensión por texto
    df_textos_aggr = df_long.groupby("texto_codigo")[DIMENSIONES].mean().reset_index()
    df_textos_aggr = df_textos_aggr.rename(columns={"texto_codigo": "codigo"})
    
    # Cruzar con tabla maestra y métricas automáticas
    df_textos = df_textos_aggr.merge(tabla_maestra, on="codigo", how="left")
    
    if Path(METRICAS_AUTO).exists():
        df_metricas = pd.read_excel(METRICAS_AUTO)
        df_textos = df_textos.merge(
            df_metricas[["codigo", "mtld", "perplexity", "bertscore_vs_prompt"]],
            on="codigo",
            how="left"
        )
        print("  ✓ Métricas automáticas integradas")
    
    # ---------- Análisis ----------
    print("\n[5/5] Ejecutando análisis...")
    
    desc_origen = descriptivos_por_origen(df_textos)
    desc_fuente = descriptivos_por_fuente(df_textos)
    desc_prompt = descriptivos_por_prompt(df_textos)
    tests = tests_humano_vs_ia(df_textos)
    
    if "mtld" in df_textos.columns:
        correlaciones = correlaciones_metricas_jueces(df_textos)
    else:
        correlaciones = pd.DataFrame()
    
    resumen_proc, matriz_proc = analisis_procedencia(df_long, tabla_maestra)
    
    # ---------- Mostrar resultados ----------
    print("\n" + "=" * 80)
    print("RESULTADOS")
    print("=" * 80)
    
    print("\n--- ICC INTER-JUECES ---")
    print(df_icc.to_string(index=False))
    
    print("\n\n--- DESCRIPTIVOS POR ORIGEN ---")
    print(desc_origen)
    
    print("\n\n--- TESTS HUMANO vs IA ---")
    print(tests.to_string(index=False))
    
    if not correlaciones.empty:
        print("\n\n--- CORRELACIONES MÉTRICAS AUTOMÁTICAS vs JUECES ---")
        print(correlaciones.to_string(index=False))
    
    print("\n\n--- PROCEDENCIA PERCIBIDA ---")
    print(resumen_proc.to_string(index=False))
    if not matriz_proc.empty:
        print("\nMatriz de confusión (origen real x procedencia percibida):")
        print(matriz_proc)
    
    # ---------- Guardar todo ----------
    df_long.to_csv("respuestas_jueces_long.csv", index=False, encoding="utf-8")
    
    with pd.ExcelWriter("analisis_completo.xlsx") as writer:
        df_long.to_excel(writer, sheet_name="respuestas_long", index=False)
        df_textos.to_excel(writer, sheet_name="textos_agregados", index=False)
        df_icc.to_excel(writer, sheet_name="ICC", index=False)
        desc_origen.to_excel(writer, sheet_name="desc_origen")
        desc_fuente.to_excel(writer, sheet_name="desc_fuente")
        desc_prompt.to_excel(writer, sheet_name="desc_prompt")
        tests.to_excel(writer, sheet_name="tests_humano_vs_IA", index=False)
        if not correlaciones.empty:
            correlaciones.to_excel(writer, sheet_name="correlaciones_metricas", index=False)
        resumen_proc.to_excel(writer, sheet_name="procedencia_resumen", index=False)
        if not matriz_proc.empty:
            matriz_proc.to_excel(writer, sheet_name="procedencia_matriz")
    
    print("\n" + "=" * 80)
    print("✓ respuestas_jueces_long.csv guardado")
    print("✓ analisis_completo.xlsx guardado (múltiples hojas)")
    print("=" * 80)


if __name__ == "__main__":
    main()
