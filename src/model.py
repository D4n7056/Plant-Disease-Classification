
import torch
import torch.nn as nn
from torchvision import models


# ==========================================
# 1. CONFIGURACION
# ==========================================

NUM_CLASSES = 38


# ==========================================
# 2. CREAR MODELO RESNET-50
# ==========================================

def create_model(num_classes=NUM_CLASSES, freeze_backbone=True):

    # Cargar ResNet-50 con pesos preentrenados de ImageNet
    weights = models.ResNet50_Weights.DEFAULT

    model = models.resnet50(weights=weights)

    # Congelar los parámetros de la red original
    if freeze_backbone:

        for param in model.parameters():
            param.requires_grad = False

    # Sustituir la capa clasificadora original
    num_features = model.fc.in_features

    model.fc = nn.Linear(
        num_features,
        num_classes
    )

    return model


# ==========================================
# 3. DESCONGELAR ULTIMAS CAPAS
# ==========================================

def unfreeze_last_layers(model):

    # Descongelar layer4
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Mantener entrenable la capa clasificadora
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


# ==========================================
# 4. CONTAR PARAMETROS
# ==========================================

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


# ==========================================
# 5. PRUEBA DEL MODELO
# ==========================================

if __name__ == "__main__":

    model = create_model()

    count_parameters(model)

    dummy_input = torch.randn(32, 3, 224, 224)

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    print("Forma de entrada:", dummy_input.shape)
    print("Forma de salida:", output.shape)
