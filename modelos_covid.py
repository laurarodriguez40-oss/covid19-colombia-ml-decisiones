"""
Casos positivos de COVID-19 en Colombia · Modelos de Machine Learning
Se ejecuta después de limpieza_covid.py (lee covid_colombia_limpio.parquet)

Problema de decisión: cómo asignar camas UCI, personal y campañas de prevención
por territorio y grupo de edad.

  A. SUPERVISADO     ¿Qué casos tienen más riesgo de fallecer?
                     Regresión Logística vs. HistGradientBoosting (clasificación binaria)
  B. NO SUPERVISADO  ¿Qué perfiles epidemiológicos tienen los municipios?
                     K-Means sobre municipios (letalidad reservada para validar)
  C. ANOMALÍAS       ¿Qué días se salen de lo normal en la serie diaria?
                     Isolation Forest

Salidas: figuras/04..10_*.png y tablas CSV para el dashboard (carpeta resultados/)
Ejecutar dentro del entorno virtual:  python modelos_covid.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUTA_PARQUET = "covid_colombia_limpio.parquet"
DIR_FIG, DIR_RES = Path("figuras"), Path("resultados")
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)
SEED = 42
N_TRAIN = 1_000_000      # muestra de entrenamiento (con 1 millón el resultado es igual y tarda minutos, no horas)
MIN_CASOS_MPIO = 500     # municipios con pocos casos tienen letalidad muy inestable
ROJO, AZUL, GRIS, VERDE = "#c0392b", "#2e86ab", "#9aa5b1", "#3d9970"

pd.set_option("display.width", 220)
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


df = pd.read_parquet(RUTA_PARQUET)
print(f"Dataset limpio: {len(df):,} casos")


# =============================================================================
# A. APRENDIZAJE SUPERVISADO: ¿FALLECE O SE RECUPERA?
# =============================================================================
titulo("A.1 TARGET Y PARTICIÓN TEMPORAL")

# Target: solo casos con desenlace cerrado. Activos y fallecidos por otra causa no son ninguna de las dos clases.
cerrados = df[df["recuperado"].isin(["RECUPERADO", "FALLECIDO"])].copy()
cerrados["target"] = (cerrados["recuperado"] == "FALLECIDO").astype("int8")

# Predictores: solo lo que se conoce al momento del diagnóstico.
# Fuera (fuga de datos): estado, recuperado, fecha_muerte, fecha_recuperacion, tipo_recuperacion.
# Fuera (dudosas): es_asintomatico y días síntomas-diagnóstico dependen de cómo se registró el caso
# (quien muere casi siempre tiene síntomas registrados; hay diagnósticos post mortem).
num = ["edad_anios"]
cat = ["sexo", "departamento_mapa", "tipo_contagio", "pertenencia_etnica"]
for c in cat:
    cerrados[c] = cerrados[c].astype(str).astype("category")

# Partición temporal: el pasado entrena y el futuro prueba (así se usaría en la realidad).
# 70 % entrenamiento | 10 % validación (para elegir el umbral) | 20 % prueba
cerrados = cerrados.sort_values("fecha_notificacion").reset_index(drop=True)
n = len(cerrados)
train = cerrados.iloc[: int(n * 0.7)]
val = cerrados.iloc[int(n * 0.7): int(n * 0.8)]
test = cerrados.iloc[int(n * 0.8):]
train = train.sample(n=min(N_TRAIN, len(train)), random_state=SEED)

print(f"Casos cerrados: {n:,} | letalidad global: {cerrados['target'].mean() * 100:.2f}%")
for nombre, parte in [("Entrenamiento", train), ("Validación", val), ("Prueba", test)]:
    print(f"{nombre:<14} {parte['fecha_notificacion'].min():%Y-%m-%d} a {parte['fecha_notificacion'].max():%Y-%m-%d}"
          f" | {len(parte):>9,} casos | letalidad {parte['target'].mean() * 100:.2f}%")

titulo("A.2 ENTRENAMIENTO: REGRESIÓN LOGÍSTICA vs. HISTGRADIENTBOOSTING")

# Regresión logística: escala la edad y convierte las categóricas en columnas 0/1 (One-Hot)
logreg = Pipeline([
    ("pre", ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100), cat),
    ])),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])

# HistGradientBoosting: árboles sucesivos; usa las categóricas directamente y no necesita escalar
hgb = HistGradientBoostingClassifier(categorical_features="from_dtype", class_weight="balanced",
                                     max_iter=300, learning_rate=0.1, early_stopping=True, random_state=SEED)

modelos = {"Regresión logística": logreg, "HistGradientBoosting": hgb}
X = lambda d: d[num + cat]
filas, probas, umbrales = [], {}, {}
for nombre, modelo in modelos.items():
    modelo.fit(X(train), train["target"])

    # Umbral elegido en VALIDACIÓN (no en prueba): el que maximiza F1 de la clase fallecido
    p_val = modelo.predict_proba(X(val))[:, 1]
    prec, rec, umb = precision_recall_curve(val["target"], p_val)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    umbrales[nombre] = umb[np.argmax(f1s[:-1])]

    proba = modelo.predict_proba(X(test))[:, 1]
    probas[nombre] = proba
    for etiqueta, u in [("0.50", 0.5), ("F1 val", umbrales[nombre])]:
        pred = (proba >= u).astype(int)
        filas.append({"Modelo": nombre, "Umbral": f"{etiqueta} ({u:.3f})",
                      "Accuracy": accuracy_score(test["target"], pred),
                      "Precisión": precision_score(test["target"], pred),
                      "Recall": recall_score(test["target"], pred),
                      "F1": f1_score(test["target"], pred),
                      "ROC-AUC": roc_auc_score(test["target"], proba),
                      "PR-AUC": average_precision_score(test["target"], proba)})
    print(f"{nombre}: entrenado")

metricas = pd.DataFrame(filas).set_index(["Modelo", "Umbral"]).round(4)
titulo("A.3 MÉTRICAS EN PRUEBA (clase positiva = fallecido)")
print(metricas.to_string())
print(f"\nReferencia: PR-AUC de un modelo al azar = letalidad en prueba = {test['target'].mean():.4f}")
metricas.to_csv(DIR_RES / "metricas_supervisado.csv")

# Figura: curvas ROC y Precisión-Recall
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for (nombre, proba), color in zip(probas.items(), [AZUL, ROJO]):
    fpr, tpr, _ = roc_curve(test["target"], proba)
    ax[0].plot(fpr, tpr, color=color, label=f"{nombre} (AUC {roc_auc_score(test['target'], proba):.3f})")
    p, r, _ = precision_recall_curve(test["target"], proba)
    ax[1].plot(r, p, color=color, label=f"{nombre} (AP {average_precision_score(test['target'], proba):.3f})")
ax[0].plot([0, 1], [0, 1], "--", color=GRIS, label="Azar")
ax[0].set(title="Curva ROC", xlabel="Falsos positivos", ylabel="Verdaderos positivos")
ax[1].axhline(test["target"].mean(), ls="--", color=GRIS, label="Azar")
ax[1].set(title="Curva Precisión-Recall (clase fallecido)", xlabel="Recall", ylabel="Precisión")
for a in ax:
    a.legend(fontsize=8)
guardar(fig, "04_curvas_roc_pr.png")

# Figura: matrices de confusión con el umbral elegido en validación
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (nombre, proba) in zip(ax, probas.items()):
    cm = confusion_matrix(test["target"], (proba >= umbrales[nombre]).astype(int))
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set(title=f"{nombre}\n(umbral {umbrales[nombre]:.3f})", xticks=[0, 1], yticks=[0, 1],
          xticklabels=["Recuperado", "Fallecido"], yticklabels=["Recuperado", "Fallecido"],
          xlabel="Predicho", ylabel="Real")
    a.grid(False)
guardar(fig, "05_matrices_confusion.png")

titulo("A.4 INTERPRETACIÓN: ODDS RATIOS DE LA REGRESIÓN LOGÍSTICA")
# Odds ratio > 1 = más riesgo; < 1 = menos riesgo. Como el One-Hot conserva todas las categorías,
# cada comparación se calcula contra una referencia explícita (resta de coeficientes).
pre, clf = logreg.named_steps["pre"], logreg.named_steps["clf"]
coefs = pd.Series(clf.coef_[0], index=pre.get_feature_names_out())
OR = lambda a, b: np.exp(coefs[f"cat__{a}"] - coefs[f"cat__{b}"])
or_edad_10 = np.exp(coefs["num__edad_anios"] / pre.named_transformers_["num"].scale_[0] * 10)
print(f"Edad: cada 10 años más multiplican el odds de fallecer por {or_edad_10:.2f}")
print(f"Sexo: mujer frente a hombre = {OR('sexo_F', 'sexo_M'):.2f}")
print(f"Contagio: relacionado frente a comunitario = {OR('tipo_contagio_RELACIONADO', 'tipo_contagio_COMUNITARIA'):.2f}")
deptos = coefs[coefs.index.str.startswith("cat__departamento_mapa_")]
deptos = np.exp(deptos - deptos.mean()).sort_values()       # frente al departamento promedio
deptos.index = deptos.index.str.replace("cat__departamento_mapa_", "")
print("\nDepartamentos frente al promedio, a igual edad y sexo")
print("Mayor riesgo:\n" + deptos.tail(5)[::-1].round(2).to_string())
print("Menor riesgo:\n" + deptos.head(5).round(2).to_string())

titulo("A.5 USO PARA DECIDIR: RIESGO POR GRUPO DE EDAD Y DEPARTAMENTO")
# class_weight="balanced" infla las probabilidades: sirven para ORDENAR el riesgo, no como % exacto.
# Para estimar fallecidos esperados se recalibran desplazando el intercepto en escala logit hasta que
# el total esperado coincida con la letalidad del periodo (estandarización indirecta: compara territorios
# y grupos de edad con la misma letalidad total).
p = np.clip(probas["Regresión logística"], 1e-6, 1 - 1e-6)
logit = np.log(p / (1 - p))
bajo, alto = -20.0, 20.0
for _ in range(60):                       # bisección: busca el desplazamiento b
    b = (bajo + alto) / 2
    if (1 / (1 + np.exp(-(logit + b)))).mean() > test["target"].mean():
        alto = b
    else:
        bajo = b
p_cal = 1 / (1 + np.exp(-(logit + b)))
riesgo = test.assign(prob=p_cal, grupo_edad=pd.cut(test["edad_anios"], [0, 20, 40, 60, 70, 80, 200],
                                                    labels=["0-19", "20-39", "40-59", "60-69", "70-79", "80+"],
                                                    right=False))
por_edad = riesgo.groupby("grupo_edad", observed=True).agg(
    casos=("target", "size"), fallecidos_reales=("target", "sum"), fallecidos_esperados=("prob", "sum"))
por_edad["% de casos"] = (por_edad["casos"] / por_edad["casos"].sum() * 100).round(1)
por_edad["% de fallecidos"] = (por_edad["fallecidos_reales"] / por_edad["fallecidos_reales"].sum() * 100).round(1)
print(por_edad.round(0).to_string())

por_depto = riesgo.groupby("departamento_mapa", observed=True).agg(
    casos=("target", "size"), fallecidos_reales=("target", "sum"), fallecidos_esperados=("prob", "sum"))
por_depto["exceso_%"] = ((por_depto["fallecidos_reales"] / por_depto["fallecidos_esperados"] - 1) * 100).round(1)
por_depto = por_depto[por_depto["casos"] >= 5000].sort_values("exceso_%", ascending=False)
print("\nDepartamentos con más fallecidos de los esperados por su perfil de edad y sexo (≥ 5.000 casos en prueba):")
print(por_depto.head(8).round(1).to_string())
riesgo.groupby(["departamento_mapa", "grupo_edad"], observed=True).agg(
    casos=("target", "size"), fallecidos=("target", "sum"), fallecidos_esperados=("prob", "sum")
).reset_index().to_csv(DIR_RES / "riesgo_departamento_edad.csv", index=False, encoding="utf-8-sig")


# =============================================================================
# B. APRENDIZAJE NO SUPERVISADO: PERFILES EPIDEMIOLÓGICOS DE MUNICIPIOS
# =============================================================================
titulo("B.1 TABLA DE MUNICIPIOS (una fila por municipio)")

# Velocidad de propagación: días desde el primer caso hasta acumular el 50 % de los casos del municipio
diario_mpio = df.groupby(["cod_divipola_mpio", "fecha_diagnostico"], observed=True).size().rename("casos").reset_index()
diario_mpio["acum"] = diario_mpio.groupby("cod_divipola_mpio", observed=True)["casos"].cumsum()
diario_mpio["total"] = diario_mpio.groupby("cod_divipola_mpio", observed=True)["casos"].transform("sum")
primer = diario_mpio.groupby("cod_divipola_mpio", observed=True)["fecha_diagnostico"].min()
mitad = diario_mpio[diario_mpio["acum"] >= diario_mpio["total"] / 2].groupby("cod_divipola_mpio", observed=True)["fecha_diagnostico"].min()

df["dias_sint_diag"] = (df["fecha_diagnostico"] - df["fecha_inicio_sintomas"]).dt.days   # oportunidad de diagnóstico
df["fallecido"] = df["recuperado"].eq("FALLECIDO")
df["cerrado"] = df["recuperado"].isin(["FALLECIDO", "RECUPERADO"])

mpios = df.groupby("cod_divipola_mpio", observed=True).agg(
    municipio=("municipio", "first"), departamento=("departamento_mapa", "first"), casos=("id_caso", "size"),
    edad_mediana=("edad_anios", "median"),
    dias_sintomas_diagnostico=("dias_sint_diag", "median"),
    fallecidos=("fallecido", "sum"), cerrados=("cerrado", "sum"),
)
mpios["dias_al_50pct"] = (mitad - primer).dt.days

# Intensidad de la ola: % de todos los casos del municipio que se concentró en sus peores 30 días seguidos
pico_30d = diario_mpio.set_index("fecha_diagnostico").groupby("cod_divipola_mpio", observed=True)["casos"].apply(
    lambda s: s.asfreq("D", fill_value=0).rolling(30).sum().max() / s.sum() * 100)
mpios["pct_pico_30d"] = pico_30d
# Letalidad: se RESERVA para validar los clústeres (no entra al K-Means), igual que Churn en la guía Teleco
mpios["letalidad_pct"] = mpios["fallecidos"] / mpios["cerrados"] * 100
mpios = mpios[mpios["casos"] >= MIN_CASOS_MPIO].dropna()

# es_asintomatico no se usa: depende de cómo registra cada territorio (Bogotá registra 24 %, el resto casi 0 %)
variables_km = ["edad_mediana", "dias_al_50pct", "pct_pico_30d", "dias_sintomas_diagnostico"]
print(f"Municipios con ≥ {MIN_CASOS_MPIO} casos: {len(mpios)} ({mpios['casos'].sum() / len(df) * 100:.1f}% de los casos)")
print("Variables del K-Means:", variables_km, "| letalidad_pct reservada para validar")
print(mpios[variables_km + ["letalidad_pct"]].describe().round(1).to_string())

titulo("B.2 ELECCIÓN DE K: CODO Y SILUETA")
escalador = StandardScaler()
X_km = escalador.fit_transform(mpios[variables_km])
ks = range(2, 9)
inercias, siluetas = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X_km)
    inercias.append(km.inertia_)
    siluetas.append(silhouette_score(X_km, km.labels_))
print(pd.DataFrame({"k": list(ks), "inercia": np.round(inercias, 0), "silueta": np.round(siluetas, 3)}).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(list(ks), inercias, marker="o", color=AZUL)
ax[0].set(title="Método del codo", xlabel="k", ylabel="Inercia")
ax[1].plot(list(ks), siluetas, marker="o", color=ROJO)
ax[1].set(title="Coeficiente de silueta", xlabel="k", ylabel="Silueta")
guardar(fig, "06_codo_silueta.png")

K = 5   # silueta máxima (0.248), el codo se aplana después de 5 y los 5 perfiles son interpretables
km = KMeans(n_clusters=K, n_init=20, random_state=SEED)
mpios["cluster"] = km.fit_predict(X_km)
print(f"\nK elegido = {K} | silueta = {silhouette_score(X_km, mpios['cluster']):.3f}")

estab = [adjusted_rand_score(mpios["cluster"], KMeans(n_clusters=K, n_init=20, random_state=s).fit_predict(X_km))
         for s in [1, 7, 21, 99, 123]]
print("Estabilidad (ARI frente al modelo original con 5 semillas):", np.round(estab, 3))

titulo("B.3 PERFIL DE CADA CLÚSTER Y VALIDACIÓN CON LA LETALIDAD")
perfil = mpios.groupby("cluster").agg(
    municipios=("casos", "size"), casos=("casos", "sum"), fallecidos=("fallecidos", "sum"), cerrados=("cerrados", "sum"),
    **{v: (v, "median") for v in variables_km}).astype(float)
perfil["% casos"] = (perfil["casos"] / perfil["casos"].sum() * 100).round(1)
# Validación con la variable reservada: letalidad del clúster (fallecidos / casos cerrados) y riesgo relativo
let_global = cerrados["target"].mean() * 100
perfil["letalidad_pct"] = perfil["fallecidos"] / perfil["cerrados"] * 100
perfil["riesgo_relativo"] = perfil["letalidad_pct"] / let_global
perfil = perfil.drop(columns=["fallecidos", "cerrados"]).astype({"municipios": int, "casos": int})
perfil = perfil.sort_values("letalidad_pct", ascending=False).round(1)
print(perfil.to_string())
print("\nEjemplos de municipios por clúster (los de más casos):")
for c in perfil.index:
    top = mpios[mpios["cluster"] == c].nlargest(5, "casos")
    print(f"  Clúster {c}: " + ", ".join(f"{m} ({d})" for m, d in zip(top["municipio"], top["departamento"])))
mpios.reset_index().to_csv(DIR_RES / "perfiles_municipios.csv", index=False, encoding="utf-8-sig")

# Figura: PCA de los municipios por clúster + letalidad por clúster
coords = PCA(n_components=2, random_state=SEED).fit_transform(X_km)
colores = [AZUL, ROJO, VERDE, "#b68028", "#8e44ad", GRIS, "#16a085", "#2c3e50"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for c in sorted(mpios["cluster"].unique()):
    m = (mpios["cluster"] == c).to_numpy()
    ax[0].scatter(coords[m, 0], coords[m, 1], s=12, alpha=0.7, color=colores[c], label=f"Clúster {c}")
ax[0].set(title="Municipios proyectados con PCA", xlabel="Componente 1", ylabel="Componente 2")
ax[0].legend(fontsize=8)
ax[1].bar([f"Clúster {c}" for c in perfil.index], perfil["letalidad_pct"],
          color=[colores[c] for c in perfil.index])
ax[1].axhline(let_global, ls="--", color="black", label=f"Global {let_global:.2f}%")
ax[1].set(title="Validación: letalidad por clúster\n(la letalidad NO entró al modelo)", ylabel="Letalidad (%)")
ax[1].legend(fontsize=8)
guardar(fig, "07_clusters_municipios.png")


# =============================================================================
# C. DETECCIÓN DE ANOMALÍAS EN LA SERIE DIARIA NACIONAL
# =============================================================================
titulo("C. DÍAS ANÓMALOS EN LA SERIE DIARIA (Isolation Forest)")
serie = df.groupby("fecha_diagnostico").size().asfreq("D", fill_value=0).rename("casos").to_frame()
serie["mm7"] = serie["casos"].rolling(7, min_periods=1).mean()
serie["razon_vs_mm7"] = serie["casos"] / serie["mm7"].clip(lower=1)        # pico de un día frente a su semana
serie["crecimiento_7d"] = serie["mm7"].pct_change(7).replace([np.inf, -np.inf], 0).fillna(0)
serie.loc[serie["mm7"].shift(7) < 100, "crecimiento_7d"] = 0   # al inicio cualquier aumento parece enorme
iso = IsolationForest(contamination=0.02, random_state=SEED)
serie["anomalo"] = iso.fit_predict(serie[["casos", "razon_vs_mm7", "crecimiento_7d"]]) == -1
print(f"Días analizados: {len(serie):,} | anómalos: {serie['anomalo'].sum()}")
print(serie[serie["anomalo"]].nlargest(8, "casos")[["casos", "mm7", "razon_vs_mm7"]].round(1).to_string())
serie.to_csv(DIR_RES / "serie_diaria_anomalias.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(serie.index, serie["casos"], color=GRIS, lw=0.6, label="Casos diarios")
ax.plot(serie.index, serie["mm7"], color=AZUL, lw=1.6, label="Promedio móvil 7 días")
an = serie[serie["anomalo"]]
ax.scatter(an.index, an["casos"], color=ROJO, s=18, zorder=3, label=f"Día anómalo ({len(an)})")
ax.set(title="Serie diaria de casos y días anómalos detectados", ylabel="Casos")
ax.legend(fontsize=8)
guardar(fig, "08_anomalias_serie_diaria.png")

print("\nListo. Tablas para el dashboard en la carpeta resultados/")
