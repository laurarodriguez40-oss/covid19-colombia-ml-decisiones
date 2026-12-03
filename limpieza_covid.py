"""
Casos positivos de COVID-19 en Colombia · Carga, EDA y limpieza
Fuente: Datos Abiertos Colombia (datos.gov.co), conjunto gt2j-8ykr

Entrada : Casos_positivos_de_COVID-19_en_Colombia._20261128.csv (en la misma carpeta)
Salidas : covid_colombia_limpio.parquet   dataset limpio para los modelos y Power BI
          tabla_antes_despues.csv          5 casos reales antes y después de limpiar
          figuras/01..03_*.png             gráficas de exploración y limpieza

Ejecutar dentro del entorno virtual:
    pip install -r requirements.txt
    python limpieza_covid.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import matplotlib
matplotlib.use("Agg")  # guarda las gráficas como PNG sin abrir ventanas
import matplotlib.pyplot as plt

RUTA_CSV = "Casos_positivos_de_COVID-19_en_Colombia._20261128.csv"
RUTA_PARQUET = "covid_colombia_limpio.parquet"
DIR_FIG = Path("figuras")
DIR_FIG.mkdir(exist_ok=True)
SEED = 42
ROJO, AZUL, GRIS = "#c0392b", "#2e86ab", "#9aa5b1"

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")


def titulo(texto):
    print(f"\n{'=' * 80}\n{texto}\n{'=' * 80}")


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_FIG / nombre, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"-> figura guardada: {DIR_FIG / nombre}")


def por_categorias(s, funcion):
    """Aplica `funcion` solo a los valores únicos de la columna y copia el resultado a cada fila.
    Con 6,4 millones de filas y pocos valores distintos es mucho más rápido y ahorra memoria."""
    s = s.astype("category")
    nuevos = pd.Series(funcion(pd.Series(s.cat.categories)).to_numpy())
    return pd.Series(nuevos.reindex(s.cat.codes.to_numpy()).to_numpy(), index=s.index)


# =============================================================================
# 1. DATASET: CARGA Y PRIMERA EXPLORACIÓN
# =============================================================================
titulo("1. CARGA DEL DATASET")

# Carga eficiente: todas las columnas como categoría, salvo el ID (cada valor es distinto).
# Con pd.read_csv normal el archivo necesita varios GB de RAM; así cabe en menos de 1 GB.
encabezado = pd.read_csv(RUTA_CSV, nrows=0).columns
tipos = {c: pa.string() if c == "ID de caso" else pa.dictionary(pa.int32(), pa.string()) for c in encabezado}
tabla = pv.read_csv(RUTA_CSV, convert_options=pv.ConvertOptions(column_types=tipos, strings_can_be_null=True))

# El ID trae separador de miles ("1,556,979"): se cuenta y se convierte a entero antes de pasar a pandas
id_txt = tabla["ID de caso"]
ids_con_coma = pc.sum(pc.match_substring(id_txt, ",")).as_py()
tabla = tabla.set_column(tabla.schema.get_field_index("ID de caso"), "ID de caso",
                         pc.cast(pc.replace_substring(id_txt, ",", ""), pa.int32()))
df = tabla.to_pandas(self_destruct=True, split_blocks=True)
del tabla, id_txt

filas_antes, cols_antes = df.shape
print(f"Filas: {filas_antes:,} | Columnas: {cols_antes} | Memoria: {df.memory_usage(deep=True).sum() / 1e6:,.0f} MB")
print("\nPrimeras 3 filas (traspuestas: una fila por columna):")
print(df.head(3).T.to_string())

# Perfil de columnas: tipo de dato, % de nulos, valores distintos y un ejemplo
titulo("PERFIL DE COLUMNAS")
perfil_cols = pd.DataFrame({
    "% nulos": (df.isna().mean() * 100).round(2),
    "valores distintos": df.nunique(),
    "ejemplo": df.iloc[0].astype(str),
})
print(perfil_cols.to_string())

# Diccionario de datos: rol de cada columna en el análisis
titulo("DICCIONARIO DE DATOS")
diccionario = pd.DataFrame(
    [
        ("fecha reporte web", "Fecha", "Fecha en que se publicó el caso en el reporte web"),
        ("ID de caso", "Identificador", "Número único del caso (se excluye de los modelos)"),
        ("Fecha de notificación", "Fecha", "Fecha de notificación; se usa para la partición temporal"),
        ("Código DIVIPOLA depto / municipio", "Identificador", "Códigos oficiales del DANE"),
        ("Nombre departamento / municipio", "Categórica", "Ubicación del caso"),
        ("Edad y Unidad de medida de edad", "Numérica", "Edad con su unidad (1 = años, 2 = meses, 3 = días)"),
        ("Sexo", "Categórica", "F o M"),
        ("Tipo de contagio", "Categórica", "Comunitaria, relacionado o importado"),
        ("Ubicación del caso", "Categórica", "Casa, hospital, etc. (se elimina: filtra el desenlace)"),
        ("Estado", "Categórica", "Gravedad o fallecido (es parte del desenlace: no es predictor)"),
        ("Recuperado", "Categórica", "Recuperado, fallecido o activo (fuente del target)"),
        ("Fecha de inicio de síntomas / diagnóstico", "Fecha", "Fechas clínicas del caso"),
        ("Fecha de muerte / recuperación", "Fecha", "Desenlace (no son predictores)"),
        ("Tipo de recuperación", "Categórica", "PCR o tiempo (desenlace: no es predictor)"),
        ("Pertenencia étnica / grupo étnico", "Categórica", "Grupo étnico del caso"),
        ("Código ISO / Nombre del país", "Categórica", "Casi vacías (>99 % nulos)"),
    ],
    columns=["Columna", "Tipo", "Descripción / rol"],
)
print(diccionario.to_string(index=False))

# EDA inicial: nulos por columna (%) antes de limpiar
titulo("EDA INICIAL")
nulos_antes = (df.isna().mean() * 100).sort_values()
na = nulos_antes[nulos_antes > 0]

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(na.index, na.values, color=[ROJO if v > 90 else AZUL for v in na.values])
for i, v in enumerate(na.values):
    ax.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=8)
ax.set(title="Nulos por columna (rojo: más del 90 %)", xlabel="% de nulos", xlim=(0, 112))
guardar(fig, "01_nulos_por_columna.png")

# Duplicados, caracteres especiales y categorías mal escritas
tiene_coma = lambda col: por_categorias(df[col], lambda c: c.str.contains(",", regex=False)).fillna(False).sum()

print("IDs duplicados:", df["ID de caso"].duplicated().sum())
codigos = df.drop(columns="ID de caso").apply(lambda c: c.cat.codes)          # filas iguales salvo el ID
print("Filas iguales salvo el ID:", f"{pd.util.hash_pandas_object(codigos, index=False).duplicated().sum():,}",
      "(no se borran: son personas distintas con los mismos atributos)")
del codigos
print("ID con comas (contados al cargar y ya convertidos a número):", f"{ids_con_coma:,}")
print("DIVIPOLA municipio con comas:", f"{tiene_coma('Código DIVIPOLA municipio'):,}")
print("Unidad de edad:", df["Unidad de medida de edad"].value_counts().to_dict())
print("Estado:", df["Estado"].value_counts(dropna=False).to_dict())
print("Sexo:", df["Sexo"].value_counts().to_dict())


# =============================================================================
# 2. LIMPIEZA DE DATOS
# =============================================================================
titulo("2. LIMPIEZA")

# 2.1 Nombres en snake_case sin tildes
renombre = {
    "fecha reporte web": "fecha_reporte_web", "ID de caso": "id_caso",
    "Fecha de notificación": "fecha_notificacion", "Código DIVIPOLA departamento": "cod_divipola_depto",
    "Nombre departamento": "departamento", "Código DIVIPOLA municipio": "cod_divipola_mpio",
    "Nombre municipio": "municipio", "Edad": "edad_original", "Unidad de medida de edad": "unidad_edad",
    "Sexo": "sexo", "Tipo de contagio": "tipo_contagio", "Ubicación del caso": "ubicacion_caso",
    "Estado": "estado", "Código ISO del país": "cod_iso_pais", "Nombre del país": "nombre_pais",
    "Recuperado": "recuperado", "Fecha de inicio de síntomas": "fecha_inicio_sintomas",
    "Fecha de muerte": "fecha_muerte", "Fecha de diagnóstico": "fecha_diagnostico",
    "Fecha de recuperación": "fecha_recuperacion", "Tipo de recuperación": "tipo_recuperacion",
    "Pertenencia étnica": "pertenencia_etnica", "Nombre del grupo étnico": "nombre_grupo_etnico",
}
df = df.rename(columns=renombre)

# Casos de ejemplo guardados en crudo (para la tabla antes/después del final)
condiciones = {
    "Recuperado": df["recuperado"].eq("Recuperado"),
    "Fallecido COVID": df["recuperado"].eq("Fallecido"),
    "Fallecido otra causa": df["estado"].isna(),
    "Bebé (meses)": df["unidad_edad"].eq("2"),
    "Barranquilla": df["departamento"].eq("BARRANQUILLA"),
}
ids_ejemplo = {nombre: df.loc[m.idxmax(), "id_caso"] for nombre, m in condiciones.items()}
antes = df[df["id_caso"].isin(list(ids_ejemplo.values()))].set_index("id_caso").astype("string")

# 2.2 Eliminar columnas: casi vacías o con fuga de datos
# ubicacion_caso repite 'estado' e incluye el valor "Fallecido", es decir, el desenlace
cols_texto = ["sexo", "estado", "recuperado", "tipo_recuperacion", "departamento", "municipio", "tipo_contagio"]
cats_antes = {c: df[c].nunique() for c in cols_texto}
df = df.drop(columns=["cod_iso_pais", "nombre_pais", "nombre_grupo_etnico", "ubicacion_caso"])

# 2.3 Códigos DIVIPOLA: quitar comas y fijar la longitud oficial (05, 05001)
df["cod_divipola_depto"] = por_categorias(df["cod_divipola_depto"], lambda c: c.str.replace(",", "").str.zfill(2))
df["cod_divipola_mpio"] = por_categorias(df["cod_divipola_mpio"], lambda c: c.str.replace(",", "").str.zfill(5))

# Departamento para el mapa: Barranquilla, Cartagena y Santa Marta vienen como departamentos propios;
# los dos primeros dígitos del código de municipio dan el departamento real (08001 -> 08 Atlántico)
df["cod_depto_mapa"] = por_categorias(df["cod_divipola_mpio"], lambda c: c.str[:2])

# 2.4 Edad: eliminar unidades inválidas (4 y 5) y llevar todo a años
df["unidad_edad"] = por_categorias(df["unidad_edad"], pd.to_numeric)
df["edad_original"] = por_categorias(df["edad_original"], pd.to_numeric)
validas = df["unidad_edad"].isin([1, 2, 3])
print("Filas eliminadas por unidad de edad inválida:", (~validas).sum())
df = df[validas].reset_index(drop=True)
df["edad_anios"] = (df["edad_original"] / df["unidad_edad"].map({1: 1, 2: 12, 3: 365})).astype("float32")
df = df.drop(columns=["edad_original", "unidad_edad"])

# 2.5 Normalizar texto (espacios y mayúsculas) y convertir fechas
for col in cols_texto:
    df[col] = por_categorias(df[col], lambda c: c.str.strip().str.upper())
cats_despues = {c: df[c].nunique() for c in cols_texto}   # se mide justo después de normalizar

pares = df[["cod_divipola_depto", "departamento"]].drop_duplicates()
nombres_depto = pares[pares["cod_divipola_depto"].str.len() == 2].set_index("cod_divipola_depto")["departamento"]
df["departamento_mapa"] = df["cod_depto_mapa"].map(nombres_depto)

cols_fechas = ["fecha_reporte_web", "fecha_notificacion", "fecha_inicio_sintomas",
               "fecha_muerte", "fecha_diagnostico", "fecha_recuperacion"]
for col in cols_fechas:
    df[col] = pd.to_datetime(por_categorias(
        df[col], lambda c: pd.to_datetime(c, format="%Y-%m-%d %H:%M:%S", errors="coerce")))
print(f"Diagnósticos desde {df['fecha_diagnostico'].min():%Y-%m-%d} hasta {df['fecha_diagnostico'].max():%Y-%m-%d}")

# 2.6 Nulos según su significado (no se rellenan con la moda)
df["es_asintomatico"] = df["fecha_inicio_sintomas"].isna()       # sin fecha de síntomas = asintomático

otra_causa = df["estado"].isna() & df["fecha_muerte"].notna()      # murió, pero no por COVID
print(f"Nulos de estado: {df['estado'].isna().sum():,} | con fecha de muerte: {otra_causa.sum():,}")
df.loc[otra_causa, "estado"] = "FALLECIDO_OTRA_CAUSA"
df["estado"] = df["estado"].fillna("SIN_DATO")
df.loc[df["recuperado"].isna() & df["fecha_muerte"].notna(), "recuperado"] = "FALLECIDO_OTRA_CAUSA"
df["recuperado"] = df["recuperado"].fillna("SIN_DATO")
df["tipo_recuperacion"] = df["tipo_recuperacion"].fillna("NO_APLICA")

mapa_etnia = {"1": "INDIGENA", "2": "ROM", "3": "RAIZAL", "4": "PALENQUERO", "5": "NEGRO_AFRO", "6": "OTRO"}
df["pertenencia_etnica"] = por_categorias(df["pertenencia_etnica"], lambda c: c.map(mapa_etnia)).fillna("SIN_INFORMACION")

# 2.7 Valores atípicos y coherencia de fechas
# Las edades > límite IQR son posibles (y el grupo con más letalidad): se conservan.
# Muerte antes del diagnóstico = prueba tomada después de morir (post mortem): se conserva.
q1, q3 = df["edad_anios"].quantile([0.25, 0.75])
lim_edad = q3 + 1.5 * (q3 - q1)
dias_muerte = (df["fecha_muerte"] - df["fecha_diagnostico"]).dt.days
print(f"Edad > {lim_edad:.0f} (límite IQR): {(df['edad_anios'] > lim_edad).sum():,} | más de 100 años: {(df['edad_anios'] > 100).sum():,}")
print(f"Muertes antes del diagnóstico (diagnóstico post mortem): {(dias_muerte < 0).sum():,}")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
version_mpl = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
horizontal = {"orientation": "horizontal"} if version_mpl >= (3, 10) else {"vert": False}
ax[0].boxplot(df["edad_anios"].sample(200_000, random_state=SEED), widths=0.5, **horizontal,
              flierprops={"marker": ".", "markersize": 2, "markeredgecolor": ROJO})
ax[0].set(title=f"Edad: atípicos por IQR (> {lim_edad:.0f} años) en rojo", xlabel="Años", yticks=[])
d = dias_muerte.dropna()
ax[1].hist(d[d.between(-60, -1)], bins=60, color=ROJO, label=f"Muerte antes del diagnóstico ({(d < 0).sum():,})")
ax[1].hist(d[d.between(0, 120)], bins=121, color=AZUL, label="Muerte después del diagnóstico")
ax[1].set(title="Días de diagnóstico a muerte", xlabel="Días (-60 a 120)")
ax[1].legend(fontsize=8)
guardar(fig, "02_atipicos_y_fechas.png")

# 2.8 Variables repetitivas a 'category' y guardado en Parquet
cols_categoricas = ["cod_divipola_depto", "departamento", "cod_divipola_mpio", "municipio", "sexo", "tipo_contagio",
                    "estado", "recuperado", "tipo_recuperacion", "pertenencia_etnica", "cod_depto_mapa", "departamento_mapa"]
for col in cols_categoricas:
    df[col] = df[col].astype("category")

df.to_parquet(RUTA_PARQUET, index=False)
print()
df.info(memory_usage="deep")


# =============================================================================
# EFECTO DE LA LIMPIEZA (ANTES VS. DESPUÉS)
# =============================================================================
titulo("EFECTO DE LA LIMPIEZA")

resumen = pd.DataFrame({
    "Antes": [f"{filas_antes:,}", cols_antes, f"{nulos_antes.gt(0).sum()}", f"{os.path.getsize(RUTA_CSV) / 1e6:,.0f} MB (CSV)"],
    "Después": [f"{len(df):,}", df.shape[1], f"{df.isna().any().sum()}", f"{os.path.getsize(RUTA_PARQUET) / 1e6:,.0f} MB (Parquet)"],
}, index=["Filas", "Columnas", "Columnas con nulos", "Tamaño en disco"])
print(resumen.to_string())
print("\nCategorías antes -> después:", {c: f"{cats_antes[c]}->{cats_despues[c]}" for c in cols_texto})

# Nulos y categorías antes vs. después
comp = pd.DataFrame({"Antes": nulos_antes.rename(renombre), "Después": df.isna().mean() * 100})
comp = comp[comp.max(axis=1) > 0].sort_values("Antes")   # sin barra azul = columna eliminada o nulo corregido

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
comp.plot.barh(ax=ax[0], color=[GRIS, AZUL], width=0.8)
ax[0].set(title="Nulos por columna (%): antes vs. después", xlabel="% de nulos")
ax[0].legend(fontsize=8)

x = np.arange(len(cols_texto))
ax[1].bar(x - 0.2, list(cats_antes.values()), 0.4, color=GRIS, label="Antes")
ax[1].bar(x + 0.2, list(cats_despues.values()), 0.4, color=AZUL, label="Después")
for i, c in enumerate(cols_texto):
    ax[1].text(i - 0.2, cats_antes[c], cats_antes[c], ha="center", va="bottom", fontsize=7)
    ax[1].text(i + 0.2, cats_despues[c], cats_despues[c], ha="center", va="bottom", fontsize=7)
ax[1].set_xticks(x, cols_texto, rotation=30, ha="right")
ax[1].set(title="Categorías distintas al normalizar texto", yscale="log")
ax[1].legend(fontsize=8)
guardar(fig, "03_antes_despues_nulos_categorias.png")


# Tabla antes/después: una fila por cada corrección, con un caso real de ejemplo
def fmt(v):
    if pd.isna(v):
        return "NaN"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


despues = df[df["id_caso"].isin(list(ids_ejemplo.values()))].set_index("id_caso")
a = lambda caso, col: fmt(antes.loc[ids_ejemplo[caso], col])       # valor ANTES de limpiar
d = lambda caso, col: fmt(despues.loc[ids_ejemplo[caso], col])     # valor DESPUÉS de limpiar

filas = [
    # (qué se corrigió, variable, caso de ejemplo, antes, después)
    ("Quitar separador de miles", "cod_divipola_mpio", "Recuperado",
     a("Recuperado", "cod_divipola_mpio"), d("Recuperado", "cod_divipola_mpio")),
    ("Código con cero inicial (formato DANE)", "cod_divipola_mpio", "Barranquilla",
     a("Barranquilla", "cod_divipola_mpio"), d("Barranquilla", "cod_divipola_mpio")),
    ("Texto en mayúsculas", "estado", "Recuperado", a("Recuperado", "estado"), d("Recuperado", "estado")),
    ("Edad en meses llevada a años", "edad_original + unidad_edad → edad_anios", "Bebé (meses)",
     f"{a('Bebé (meses)', 'edad_original')} meses", f"{d('Bebé (meses)', 'edad_anios')} años"),
    ("Nulo que significa muerte por otra causa", "estado", "Fallecido otra causa",
     a("Fallecido otra causa", "estado"), d("Fallecido otra causa", "estado")),
    ("Nulo que significa 'no aplica'", "tipo_recuperacion", "Fallecido COVID",
     a("Fallecido COVID", "tipo_recuperacion"), d("Fallecido COVID", "tipo_recuperacion")),
    ("Código de etnia traducido a nombre", "pertenencia_etnica", "Barranquilla",
     a("Barranquilla", "pertenencia_etnica"), d("Barranquilla", "pertenencia_etnica")),
    ("Distrito sumado a su departamento (mapa)", "departamento → departamento_mapa", "Barranquilla",
     a("Barranquilla", "departamento"), d("Barranquilla", "departamento_mapa")),
    ("Columna eliminada por fuga de datos", "ubicacion_caso", "Fallecido COVID",
     a("Fallecido COVID", "ubicacion_caso"), "(eliminada)"),
    ("Columna eliminada por estar casi vacía", "nombre_pais", "Recuperado",
     a("Recuperado", "nombre_pais"), "(eliminada)"),
]
tabla_ad = pd.DataFrame(filas, columns=["Qué se corrigió", "Variable", "Caso de ejemplo", "Antes", "Después"])

titulo("TABLA ANTES / DESPUÉS (una fila por corrección)")
print(tabla_ad.to_string(index=False))
tabla_ad.to_csv("tabla_antes_despues.csv", index=False, encoding="utf-8-sig")
print("\nTabla guardada en tabla_antes_despues.csv (se abre en Excel)")
print(f"Dataset limpio guardado en {RUTA_PARQUET}")
