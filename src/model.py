
import torch
import torch.nn as nn
from torchvision import models


# config 

NUM_CLASSES = 38


# modelo de red neuronal basado en ResNet-50
def create_model(num_classes=NUM_CLASSES, freeze_backbone=True):

    # ResNet-50 con pesos preentrenados de ImageNet
    weights = models.ResNet50_Weights.DEFAULT

    model = models.resnet50(weights=weights)

    # congelar los parámetros de la red original
    if freeze_backbone:

        for param in model.parameters():
            param.requires_grad = False

    # sustituir la capa clasificadora original
    num_features = model.fc.in_features

    model.fc = nn.Linear(
        num_features,
        num_classes
    )

    return model

#definir función para descongelar las últimas capas del modelo
def unfreeze_last_layers(model):

    for param in model.layer4.parameters():
        param.requires_grad = True

    # mantener la capa final de clasificación entrenable
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


# numero de parámetros del modelo

def count_parameters(model):

    total = sum(
        param.numel()
        for param in model.parameters()
    )

    trainable = sum(
        param.numel()
        for param in model.parameters()
        if param.requires_grad
    )

    frozen = total - trainable

    print(f"Parámetros totales: {total:,}")
    print(f"Parámetros entrenables: {trainable:,}")
    print(f"Parámetros congelados: {frozen:,}")


#pruba del modelo con un tensor de entrada aleatorio 
if __name__ == "__main__":

    model = create_model()

    count_parameters(model)

    dummy_input = torch.randn(32, 3, 224, 224)

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    print("Forma de entrada:", dummy_input.shape)
    print("Forma de salida:", output.shape)
    print("manden ayuda ;(")
