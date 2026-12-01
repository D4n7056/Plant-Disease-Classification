
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==========================================
# 1. CONFIGURACION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results"
DATA_DIR = PROJECT_DIR / "data" / "processed"

# ==========================================
# 2. CARGAR RESULTADOS
# ==========================================

cm = np.load(
    RESULTS_DIR / "confusion_matrix.npy"
)

test_df = pd.read_csv(
    DATA_DIR / "test.csv"
)

class_names = (
    test_df[["label", "class_name"]]
    .drop_duplicates()
    .sort_values("label")["class_name"]
    .tolist()
)

# ==========================================
# 3. NORMALIZAR MATRIZ
# ==========================================

# Cada fila representa una clase real.
# La normalización permite observar
# el porcentaje de aciertos y errores.

cm_normalized = cm.astype(float) / cm.sum(
    axis=1,
    keepdims=True
)

# ==========================================
# 4. CALCULAR RESULTADOS
# ==========================================

correct = np.trace(cm)
total = np.sum(cm)
errors = total - correct

accuracy = correct / total * 100

print("RESULTADOS FINALES")
print("======================")
print(f"Imágenes evaluadas: {total}")
print(f"Predicciones correctas: {correct}")
print(f"Predicciones incorrectas: {errors}")
print(f"Accuracy: {accuracy:.2f}%")

# ==========================================
# 5. GRAFICAR MATRIZ DE CONFUSION
# ==========================================

plt.figure(figsize=(24, 20))

sns.heatmap(
    cm_normalized,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    vmin=0,
    vmax=1
)

plt.title(
    "Matriz de confusión normalizada - ResNet50",
    fontsize=18
)

plt.xlabel("Clase predicha", fontsize=13)
plt.ylabel("Clase real", fontsize=13)

plt.xticks(
    rotation=90,
    fontsize=8
)

plt.yticks(
    rotation=0,
    fontsize=8
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nMatriz de confusión exportada.")



# ==========================================
# 6. GRAFICAS DEL ENTRENAMIENTO
# ==========================================

import torch

history = torch.load(
    RESULTS_DIR.parent / "models" / "training_history.pth",
    map_location="cpu",
    weights_only=True
)

# Unir las dos etapas
train_loss = (
    history["head"]["train_loss"]
    + history["finetune"]["train_loss"]
)

val_loss = (
    history["head"]["val_loss"]
    + history["finetune"]["val_loss"]
)

train_acc = (
    history["head"]["train_acc"]
    + history["finetune"]["train_acc"]
)

val_acc = (
    history["head"]["val_acc"]
    + history["finetune"]["val_acc"]
)

epochs = range(1, len(train_loss) + 1)

# ==========================================
# GRAFICA DE LOSS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    epochs,
    train_loss,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    label="Validation Loss"
)

plt.axvline(
    x=len(history["head"]["train_loss"]) + 0.5,
    linestyle="--",
    label="Inicio Fine-tuning"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "loss_curves.png",
    dpi=300
)

plt.show()

# ==========================================
# GRAFICA DE ACCURACY
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    epochs,
    train_acc,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_acc,
    label="Validation Accuracy"
)

plt.axvline(
    x=len(history["head"]["train_acc"]) + 0.5,
    linestyle="--",
    label="Inicio Fine-tuning"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "accuracy_curves.png",
    dpi=300
)

plt.show()

print("Gráficas del entrenamiento guardadas.")
