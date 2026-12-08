import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("jose solis nc 1472")
os.makedirs("datos", exist_ok=True)

# Control de calidad en embotelladora (Sellada OK vs Merma)
datos_embotelladora = {
    "Botella_ID": [f"EMB-{i:03d}" for i in range(1, 13)],
    "Nivel_Llenado_ml": [500, 501, 465, 470, 500, 499, 502, 500, 468, 460, 472, 466],
    "Torque_Tapa_Nm": [1.8, 1.9, 0.6, 0.7, 1.85, 1.75, 1.95, 1.82, 0.65, 0.5, 0.75, 0.62],
    "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]  # 1=Sellada OK, 0=Merma, -1=Sin etiquetar
}

df = pd.DataFrame(datos_embotelladora)
df.to_csv("datos/embotelladora.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Merma (0)",
    1: "Sellada OK (1)"
}))

X = df[["Nivel_Llenado_ml", "Torque_Tapa_Nm"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Merma", 1: "SELLADA OK"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\nEjemplos de merma descubiertos automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 0)])

# ==========================================
# GRÁFICAS COMPARATIVAS
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que sabía el sistema al principio
sns.scatterplot(
    data=df, x="Nivel_Llenado_ml", y="Torque_Tapa_Nm",
    hue="Etiqueta", palette={-1: "lightgray", 0: "crimson", 1: "dodgerblue"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris)")
axes[0].set_xlabel("Nivel de Llenado (ml)")
axes[0].set_ylabel("Torque de Tapa (Nm)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Nivel_Llenado_ml", y="Torque_Tapa_Nm",
    hue="Estado_Final", palette={"Merma": "crimson", "SELLADA OK": "dodgerblue"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Nivel de Llenado (ml)")
axes[1].set_ylabel("Torque de Tapa (Nm)")

plt.tight_layout()
plt.show()

print("\njose solis nc 1472")