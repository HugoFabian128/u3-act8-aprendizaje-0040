# Práctica UIII Act 8: Aprendizaje No Supervisado (K-Means)
# Alumno: Hugo Fabian
# Número de Control: 0040
# Tema: Rendimiento y Recomendación de Modelos de Redes Neuronales Convolucionales (CNN)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==============================================================================
# PASO 1: Creación del Dataset de Modelos CNN (12 originales + 6 nuevos = 18)
# ==============================================================================
os.makedirs("datos", exist_ok=True)

datos_modelos_cv = {
    "Modelo_ID": [f"CNN-{i:03d}" for i in range(1, 19)],
    "FPS_Inferencia": [
        # 12 modelos originales
        120, 135, 115, 130, 12, 15, 10, 14, 48, 52, 45, 50,
        # 6 modelos nuevos agregados (Reto 1)
        145, 8, 55, 85, 92, 80
    ],
    "Parametros_Millones": [
        # 12 modelos originales
        3.5, 4.0, 3.2, 3.8, 138.0, 145.0, 130.0, 150.0, 25.0, 28.0, 23.0, 26.0,
        # 6 modelos nuevos agregados (Reto 1)
        2.8, 160.0, 24.5, 11.5, 14.0, 12.2
    ],
    "Arquitectura": [
        "MobileNet", "YOLOv8n", "ShuffleNet", "MobileNet",
        "VGG16", "ResNet152", "VGG19", "ResNet152",
        "ResNet50", "YOLOv8m", "EfficientNet", "ResNet50",
        "NanoDet", "ConvNeXt-Large", "YOLOv8m", "YOLOv8s", "EfficientNet-B2", "MobileNetV3-Large"
    ]
}

df = pd.DataFrame(datos_modelos_cv)
df.to_csv("datos/modelos_cv.csv", index=False)

print("--- DATOS ORIGINALES DE MODELOS CNN (PRIMEROS 6) ---")
print(df.head(6))

# ==============================================================================
# PASO 2: Preprocesamiento y Escalado de Datos
# ==============================================================================
X = df[["FPS_Inferencia", "Parametros_Millones"]]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# ==============================================================================
# PASO 3: Entrenamiento del Modelo K-Means con 4 Clústeres (Reto 2)
# ==============================================================================
modelo_kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- MODELOS AGRUPADOS POR EL ALGORITMO K-MEANS ---")
print(df[["Modelo_ID", "Arquitectura", "FPS_Inferencia", "Parametros_Millones", "Segmento"]])

# ==============================================================================
# PASO 4: Motor de Recomendación de Despliegue (4 Perfiles)
# ==============================================================================
# Calculamos el promedio de FPS y Parámetros de cada clúster para asignar
# automáticamente la etiqueta correcta sin importar el orden interno de K-Means.
resumen_clusters = df.groupby("Segmento")[["FPS_Inferencia", "Parametros_Millones"]].mean()

catalogo_recomendaciones = {}
nombres_perfil = {}

for cluster_id, fila in resumen_clusters.iterrows():
    fps = fila["FPS_Inferencia"]
    params = fila["Parametros_Millones"]
    
    if fps >= 105:
        nombres_perfil[cluster_id] = "Ultraligeros (Tiempo Real)"
        catalogo_recomendaciones[cluster_id] = "Desplegar en Dispositivos Edge, Drones, IoT y Móviles (Baja Latencia)"
    elif fps >= 70:
        nombres_perfil[cluster_id] = "Balanceados Ágiles"
        catalogo_recomendaciones[cluster_id] = "Desplegar en Cámaras Inteligentes, Retail y Sistemas Embebidos (Jetson)"
    elif fps >= 35:
        nombres_perfil[cluster_id] = "Gama Media (Equilibrados)"
        catalogo_recomendaciones[cluster_id] = "Desplegar en Servidores Estándar para Videovigilancia y Control Industrial"
    else:
        nombres_perfil[cluster_id] = "Pesados de Alta Capacidad"
        catalogo_recomendaciones[cluster_id] = "Desplegar en Clústeres GPU en la Nube para Diagnóstico Médico o Investigación"

df["Perfil_Modelo"] = df["Segmento"].map(nombres_perfil)
df["Recomendacion_Despliegue"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN DE ARQUITECTURAS ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Modelo {fila['Modelo_ID']} ({fila['Arquitectura']} | Grupo {fila['Segmento']} - {fila['Perfil_Modelo']}) -> {fila['Recomendacion_Despliegue']}")

# ==============================================================================
# PASO 5: Visualización Gráfica de los 4 Clústeres
# ==============================================================================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="FPS_Inferencia",
    y="Parametros_Millones",
    hue="Perfil_Modelo",
    palette="viridis",
    s=160
)

# Etiquetar cada punto con su ID
for _, fila in df.iterrows():
    plt.text(
        fila["FPS_Inferencia"] + 1.5,
        fila["Parametros_Millones"] + 1.5,
        fila["Modelo_ID"],
        fontsize=8.5
    )

plt.title("Segmentación de Modelos CNN por Rendimiento (Hugo Fabian - 0040)", fontsize=13)
plt.xlabel("Velocidad de Inferencia (FPS)", fontsize=11)
plt.ylabel("Complejidad del Modelo (Millones de Parámetros)", fontsize=11)
plt.legend(title="Perfil del Clúster")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ==============================================================================
# PASO 6: Predicción en Tiempo Real por Teclado (Reto 3)
# ==============================================================================
def recomendar_nuevo_modelo():
    print("\n========================================================")
    print("   EVALUADOR DE NUEVO MODELO CNN EN TIEMPO REAL")
    print("========================================================")
    try:
        fps_nuevo = float(input("Ingresa los FPS de inferencia del modelo (ej. 95): "))
        params_nuevo = float(input("Ingresa los millones de parámetros del modelo (ej. 12.5): "))

        # Preparamos los datos con los mismos nombres de columna para evitar advertencias
        entrada = pd.DataFrame(
            [[fps_nuevo, params_nuevo]],
            columns=["FPS_Inferencia", "Parametros_Millones"]
        )
        
        entrada_escalada = scaler.transform(entrada)
        cluster_predicho = modelo_kmeans.predict(entrada_escalada)[0]

        print("\n--- RESULTADO DE LA PREDICCIÓN ---")
        print(f"Clúster asignado: Grupo {cluster_predicho} ({nombres_perfil[cluster_predicho]})")
        print(f"Recomendación de uso: {catalogo_recomendaciones[cluster_predicho]}")
    except ValueError:
        print("Error: Debes ingresar únicamente valores numéricos.")

if __name__ == "__main__":
    recomendar_nuevo_modelo()