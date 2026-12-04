import numpy as np
import pandas as pd
import torch
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_DIR = PROJECT_DIR / "models"

# Entrenamiento y validación
h = torch.load(MODEL_DIR / "training_history.pth", map_location="cpu", weights_only=True)

print("Entrenamiento y validación por fase")
mejor_global = None
for fase in ["head", "finetune"]:
    va = h[fase]["val_acc"]
    ta = h[fase]["train_acc"]
    i = va.index(max(va))
    print(f"\n{fase}:")
    print(f"  Mejor época: {i + 1}")
    print(f"  Train Acc (mejor época):  {ta[i]:.2f}%")
    print(f"  Val Acc   (mejor época):  {va[i]:.2f}%")
    print(f"  Train Acc (última época): {ta[-1]:.2f}%")
    print(f"  Val Acc   (última época): {va[-1]:.2f}%")
    if mejor_global is None or va[i] > mejor_global[1]:
        mejor_global = (fase, va[i])

print(f"\nModelo elegido como best_model.pth: {mejor_global[0]} "
      f"(Val Acc = {mejor_global[1]:.2f}%)")

# Prueba
cm = np.load(RESULTS_DIR / "confusion_matrix.npy")
correct = np.trace(cm)
total = cm.sum()
print("\nPrueba (test)")
print(f"Imágenes evaluadas: {total}")
print(f"Correctas: {correct} | Incorrectas: {total - correct}")
print(f"Accuracy test: {100 * correct / total:.2f}%")

# Métricas por clase
report = pd.read_csv(RESULTS_DIR / "classification_report.csv", index_col=0)
print("\nResumen global (test)")
print(report.loc[["accuracy", "macro avg", "weighted avg"]].round(4))

clases = report.drop(index=["accuracy", "macro avg", "weighted avg"])
print("\n5 clases con peor F1")
print(clases.sort_values("f1-score").head(5).round(4))

# Confusiones más frecuentes
nombres = clases.index.tolist()
errores = cm.copy()
np.fill_diagonal(errores, 0)
top = np.dstack(np.unravel_index(np.argsort(-errores.ravel())[:5], errores.shape))[0]
print("\n5 confusiones más frecuentes")
for real, pred in top:
    print(f"{nombres[real]} -> {nombres[pred]}: {errores[real, pred]}")