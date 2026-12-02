import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.model import create_model, unfreeze_last_layers


#configuración de rutas y parámetros
PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32

EPOCHS_HEAD = 5
EPOCHS_FINETUNE = 10

LR_HEAD = 0.001
LR_FINETUNE = 0.0001

WEIGHT_DECAY = 0.00001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Dispositivo:", DEVICE)


# evaluar el modelo en un conjunto de datos
def evaluate(model, loader, criterion):

    model.eval()

    loss_total = 0
    correctos = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)

            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)
            loss_total += loss.item() * labels.size(0)
            correctos += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = loss_total / total
    accuracy = 100 * correctos / total

    return average_loss, accuracy

#batch normalization layers congeladas durante la fase de entrenamiento

def set_frozen_batchnorm_eval(model, phase):

    if phase == "head":

        frozen_modules = [
            model.conv1,
            model.bn1,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4
        ]

    else:

        frozen_modules = [
            model.conv1,
            model.bn1,
            model.layer1,
            model.layer2,
            model.layer3
        ]

    for module in frozen_modules:

        for layer in module.modules():

            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()

# ahora la función para entrenar el modelo en una fase específica (transfer learning o fine-tuning)

def train_one_phase(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    epochs,
    phase,
    checkpoint_name
):

    best_val_accuracy = -1.0

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for epoch in range(epochs):

        model.train()
        set_frozen_batchnorm_eval(model, phase)

        loss_total = 0
        correctos = 0
        total = 0

        progress = tqdm(
            train_loader,
            desc=f"{phase} Epoch {epoch + 1}/{epochs}"
        )

        for images, labels in progress:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            predictions = outputs.argmax(dim=1)
            loss_total += loss.item() * labels.size(0)

            correctos += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = loss_total / total
        train_accuracy = 100 * correctos / total
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_accuracy)
        history["val_acc"].append(val_accuracy)

        print(
            f"\nEpoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        # guardar el mejor modelo de acuerdo
        # con su accuracy de validacion

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                MODEL_DIR / checkpoint_name
            )

            print("Mejor modelo guardado.")

    return history, best_val_accuracy

# finalmente, la función principal que orquesta todo el proceso de entrenamiento y evaluación del modelo
# help me pleaaaaaaseeee

def main():

    # Cargar datos
    train_loader, val_loader, test_loader = (
        create_dataloaders(BATCH_SIZE)
    )

    # modelo preentrenado 
    model = create_model(
        num_classes=38,
        freeze_backbone=True
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    #transfer learning y fine-tuning en dos etapas 
    print("\nETAPA 1: TRANSFER LEARNING")

    optimizer = optim.AdamW(
        model.fc.parameters(),
        lr=LR_HEAD,
        weight_decay=WEIGHT_DECAY
    )

    history_head, best_head = train_one_phase(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        EPOCHS_HEAD,
        "head",
        "best_head.pth"
    )

    # recuperar los mejores pesos de la primera etapa
    checkpoint = torch.load(
        MODEL_DIR / "best_head.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    print("Mejor modelo de la primera etapa recuperado.")

    # very very fine-tuning, descongelar las últimas capas y entrenar (si otra vez)
    print("\nETAPA 2: FINE-TUNING")

    model = unfreeze_last_layers(model)

    optimizer = optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LR_FINETUNE,
        weight_decay=WEIGHT_DECAY
    )

    history_finetune, best_finetune = train_one_phase(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        EPOCHS_FINETUNE,
        "finetune",
        "best_finetune.pth"
    )

    # seleccionar el mejor modelo entre las dos etapas y guardarlo como "best_model.pth"
    # el mero mero, el que manda, el que decide, el que tiene la última palabra, el que se lleva la corona, 
    # el que se queda con el título de "mejor modelo" y se lo lleva a casa para presumirlo frente a todos los demás modelos 
    # que no pudieron superar su desempeño en la validación.
    if best_finetune >= best_head:
        best_checkpoint = "best_finetune.pth"
        best_accuracy = best_finetune
    else:
        best_checkpoint = "best_head.pth"
        best_accuracy = best_head

    checkpoint = torch.load(
        MODEL_DIR / best_checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    torch.save(
        model.state_dict(),
        MODEL_DIR / "best_model.pth"
    )

    print(f"Mejor accuracy de validación: {best_accuracy:.2f}%")
    print(f"Mejor modelo: {best_checkpoint}")

    # guardar el historial de entrenamiento de ambas etapas en un archivo
    torch.save(
        {
            "head": history_head,
            "finetune": history_finetune
        },
        MODEL_DIR / "training_history.pth"
    )

    print("\nEntrenamiento finalizado.")

    print("Modelo guardado en:", MODEL_DIR)


# funcion del main para ejecutar el script de entrenamiento
# si la misma de siempre 
if __name__ == "__main__":
    main()