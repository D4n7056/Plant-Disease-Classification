
from pathlib import Path
import torch

import pandas as pd
import numpy as np

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.dataset import create_dataloaders
from src.model import create_model


#volvemos a definir las rutas a los directorios
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

# creamos directorio de resultados si no existe
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# definir el uso de GPU (cuidao no pasa de alentarte la compu pero...)
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# definir constantes 
NUM_CLASSES = 38
BATCH_SIZE = 32


# cargar el modelo (el mejorcito)
def load_best_model():
    model = create_model(num_classes=NUM_CLASSES, freeze_backbone=False)
    # \(0-0) pasar el modelo del disco a la memoria
    checkpoint = torch.load(MODEL_DIR / "best_model.pth", map_location=DEVICE, weights_only=True)

    model.load_state_dict(checkpoint)
    model = model.to(DEVICE)
    model.eval()

    return model


# hacemos la evaluación 
def evaluate_test():
    # cargar conjunto de prueba
    _, _, test_loader = create_dataloaders(batch_size=BATCH_SIZE)

    model = load_best_model()

    predictions = []
    real_labels = []

    print("\nevaluando modelo con el test be ready... ")

    with torch.inference_mode():
        for images, labels in tqdm(test_loader):
            images = images.to(DEVICE)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            predictions.extend(predicted.cpu().numpy())

            real_labels.extend(labels.numpy())

# vienen las metricas de validacion 
    accuracy = accuracy_score(real_labels, predictions)

    print("\nresultados obtenidos con el test")

    print(f"Accuracy: {accuracy * 100:.2f}%")
    # nombres de las clases
    test_df = pd.read_csv(PROJECT_DIR / "data" / "processed" / "test.csv")

    class_names = (
        test_df[["label", "class_name"]]
        .drop_duplicates()
        .sort_values("label")["class_name"]
        .tolist()
    )

    report = classification_report(
        real_labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # no mover asi funciona
    report_df = pd.DataFrame(report).transpose()
    # verifica que tengas el archivo CSV
    report_df.to_csv(RESULTS_DIR / "classification_report.csv")

    #resumen
    print("\nreporte de clasificación:")
    print(
        classification_report(
            real_labels,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=class_names,
            zero_division=0
        )
    )

    # vamo con la matriz :O facilito 
    cm = confusion_matrix(real_labels, predictions, labels=list(range(NUM_CLASSES)))
    np.save(RESULTS_DIR / "confusion_matrix.npy", cm)
    print("\nmatriz de confusión guardada.")
    print("\nevaluación finalizada (easy right? <3)")

# finalmente :p , ejecutar la funcion de ejecucion
if __name__ == "__main__":
    evaluate_test()