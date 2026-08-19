from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pydantic import BaseModel

app = FastAPI(
    title="Servicio de Análisis Abalone",
    description="Servicio de análisis estadístico y aprendizaje automático",
    version="1.0"
)

# Ubicación de la base de datos
RUTA_DATOS = "abalone.data"

# Nombres de las variables
COLUMNAS = [
    "Sexo",
    "Longitud",
    "Diametro",
    "Altura",
    "Peso_total",
    "Peso_carne",
    "Peso_visceras",
    "Peso_caparazon",
    "Anillos"
]

class AbaloneEntrada(BaseModel):
    Sexo: str
    Longitud: float
    Diametro: float
    Altura: float
    Peso_total: float
    Peso_carne: float
    Peso_visceras: float
    Peso_caparazon: float

def cargar_datos():
    if not os.path.exists(RUTA_DATOS):
        raise FileNotFoundError("No se encontró el archivo abalone.data")

    datos = pd.read_csv(
        RUTA_DATOS,
        header=0,
        names=COLUMNAS
    )

    return datos


@app.get("/")
def inicio():
    return {
        "mensaje": "Servicio Abalone funcionando correctamente",
        "estado": "Activo"
    }


@app.get("/datos")
def obtener_datos():
    datos = cargar_datos()

    return {
        "filas": len(datos),
        "columnas": len(datos.columns),
        "variables": list(datos.columns),
        "primeros_10_registros": datos.head(10).to_dict(orient="records")
    }


@app.get("/resumen")
def resumen_datos():
    datos = cargar_datos()

    return {
        "filas": len(datos),
        "columnas": len(datos.columns),
        "valores_faltantes": datos.isnull().sum().to_dict(),
        "variables": list(datos.columns)
    }
@app.get("/estadisticas")
def estadisticas_datos():
    datos = cargar_datos()

    numericas = datos.select_dtypes(include=["number"])

    return {
        "promedio": numericas.mean().to_dict(),
        "mediana": numericas.median().to_dict(),
        "minimo": numericas.min().to_dict(),
        "maximo": numericas.max().to_dict(),
        "desviacion_estandar": numericas.std().to_dict()
    }
@app.get("/modelo")
def entrenar_modelo():
    datos = cargar_datos()

    # Convertir Sexo en variables numéricas
    datos_encoded = pd.get_dummies(
        datos,
        columns=["Sexo"],
        drop_first=True
    )

    # Variables predictoras (X) y variable objetivo (y)
    X = datos_encoded.drop(columns=["Anillos"])
    y = datos_encoded["Anillos"]

    # División de datos
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Entrenar modelo de Regresión Lineal
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)

    # Predicciones y métricas
    y_pred = modelo.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return {
        "mensaje": "Modelo de Regresión Lineal entrenado exitosamente",
        "MSE": round(mse, 4),
        "R2_score": round(r2, 4)
    }
   

@app.get("/modelo_rf")
def entrenar_modelo_rf():
    datos = cargar_datos()

    # Convertir Sexo en variables numéricas
    datos = pd.get_dummies(datos, columns=["Sexo"], drop_first=True)

    # Variables predictoras y variable objetivo
    X = datos.drop(columns=["Anillos"])
    y = datos["Anillos"]

    # División de datos
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Entrenar Random Forest
    modelo = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    modelo.fit(X_train, y_train)

    # Predicciones
    y_pred = modelo.predict(X_test)

    # Métricas
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return {
        "mensaje": "Random Forest entrenado exitosamente",
        "MSE": round(mse, 4),
        "R2_score": round(r2, 4)
    }
@app.post("/predecir")
def predecir_abalone(entrada: AbaloneEntrada):
    datos = cargar_datos()

    # Convertir Sexo en variables numéricas
    datos = pd.get_dummies(datos, columns=["Sexo"], drop_first=True)

    X = datos.drop(columns=["Anillos"])
    y = datos["Anillos"]

    # Entrenar modelo
    modelo = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    modelo.fit(X, y)

    # Crear datos del nuevo abalone
    nuevo = pd.DataFrame([entrada.model_dump()])

    nuevo = pd.get_dummies(nuevo, columns=["Sexo"], drop_first=True)

    # Asegurar las mismas columnas que el entrenamiento
    nuevo = nuevo.reindex(columns=X.columns, fill_value=0)

    # Realizar predicción
    prediccion = modelo.predict(nuevo)[0]

    return {
        "mensaje": "Predicción realizada exitosamente",
        "anillos_estimados": round(float(prediccion), 2)
    }
@app.get("/validacion_cruzada")
def validacion_cruzada():

    datos = cargar_datos()

    datos = pd.get_dummies(
        datos,
        columns=["Sexo"],
        drop_first=True
    )

    X = datos.drop(columns=["Anillos"])
    y = datos["Anillos"]

    modelo = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    resultados = cross_val_score(
        modelo,
        X,
        y,
        cv=kfold,
        scoring="r2"
    )

    return {
        "mensaje": "Validación cruzada realizada correctamente",
        "numero_folds": 5,
        "resultados_r2": resultados.tolist(),
        "promedio_r2": round(float(resultados.mean()), 4)
    }
@app.get("/escalamiento")
def escalamiento():

    datos = cargar_datos()

    numericas = datos.select_dtypes(include=["number"]).drop(
        columns=["Anillos"]
    )

    escalador = StandardScaler()

    datos_escalados = escalador.fit_transform(numericas)

    return {
        "mensaje": "Escalamiento realizado correctamente",
        "columnas_escaladas": list(numericas.columns),
        "primeros_5_registros": datos_escalados[:5].tolist()
    }


@app.get("/agrupamiento")
def agrupamiento():

    datos = cargar_datos()

    numericas = datos.select_dtypes(include=["number"]).drop(
        columns=["Anillos"]
    )

    escalador = StandardScaler()
    datos_escalados = escalador.fit_transform(numericas)

    modelo = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    grupos = modelo.fit_predict(datos_escalados)

    return {
        "mensaje": "Agrupamiento realizado correctamente",
        "numero_grupos": 3,
        "grupos_primeros_20": grupos[:20].tolist()
    }


@app.get("/grafico")
def grafico():

    datos = cargar_datos()

    plt.figure(figsize=(8, 6))

    plt.scatter(
        datos["Longitud"],
        datos["Diametro"],
        c=datos["Anillos"],
        cmap="viridis",
        alpha=0.7
    )

    plt.xlabel("Longitud")
    plt.ylabel("Diametro")
    plt.title("Relación entre Longitud, Diámetro y Anillos")
    plt.colorbar(label="Anillos")
    plt.grid(True)

    nombre_archivo = "grafico_abalone.png"

    plt.savefig(nombre_archivo)
    plt.close()

    return FileResponse(
        nombre_archivo,
        media_type="image/png",
        filename="grafico_abalone.png"
    )
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    with open("dashboard.html", "r", encoding="utf-8") as archivo:
        return archivo.read()
