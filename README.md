# Clasificación de enfermedades en plantas con ResNet-50

Proyecto de visión por computadora que identifica la especie de una planta y la enfermedad que presenta (o si está sana) a partir de una fotografía de su hoja. Se usa transfer learning y fine-tuning sobre una ResNet-50 preentrenada en ImageNet, con el dataset PlantVillage (38 clases).

El objetivo es entrenar un clasificador de imágenes que, dada una hoja, prediga una de 38 clases (por ejemplo, `Tomato___Late_blight` o `Apple___healthy`).

1. **Preparación de datos.** Se recorren las carpetas del dataset, se asigna un índice a cada clase y se divide el conjunto de forma estratificada:
   - 70 % entrenamiento (38,013 imágenes)
   - 15 % validación (8,146 imágenes)
   - 15 % prueba (8,146 imágenes)

   Las particiones se guardan como `train.csv`, `validation.csv` y `test.csv`.

2. **Entrenamiento en dos etapas.**
   - *Etapa 1 – Transfer learning:* se congela toda la red y solo se entrena la capa final (`fc`).
   - *Etapa 2 – Fine-tuning:* se descongela `layer4` junto con `fc` y se continúa el entrenamiento con una tasa de aprendizaje menor.
3. **Selección del mejor modelo** según la accuracy en validación, comparando ambas etapas.
4. **Evaluación final** sobre el conjunto de prueba: accuracy, reporte de clasificación por clase y matriz de confusión.
5. **Visualización** de la matriz de confusión normalizada y de las curvas de loss y accuracy.

| Componente | Detalle |
|---|---|
| Lenguaje | Python 3 |
| Framework | PyTorch y torchvision |
| Modelo base | ResNet-50 con pesos `IMAGENET1K` (`ResNet50_Weights.DEFAULT`) |
| Dataset | PlantVillage (imágenes a color, 38 clases, 54,305 imágenes) |
| Optimizador | AdamW (`weight_decay = 1e-5`) |
| Función de pérdida | CrossEntropyLoss |
| Batch size | 32 |
| Entrada | 224 × 224 px, normalizada con media y desviación de ImageNet |
| Métricas | scikit-learn (`accuracy_score`, `classification_report`, `confusion_matrix`) |
| Datos y gráficas | pandas, numpy, matplotlib, seaborn |
| Utilidades | tqdm, Pillow |

Aumento de datos (solo entrenamiento): volteo horizontal (p = 0.5), rotación de hasta 15° y variación de brillo, contraste y saturación (0.15).

## 3. ¿Qué cambia entre etapas?

| | Etapa 1: Transfer learning | Etapa 2: Fine-tuning |
|---|---|---|
| Capas entrenables | Solo `fc` | `layer4` + `fc` |
| Capas congeladas | `conv1`, `bn1`, `layer1`–`layer4` | `conv1`, `bn1`, `layer1`–`layer3` |
| Épocas | 5 | 10 |
| Learning rate | `1e-3` | `1e-4` |
| Checkpoint | `best_head.pth` | `best_finetune.pth` |

Detalles importantes del diseño:

- **BatchNorm congelada.** Las capas `BatchNorm2d` de los bloques congelados se mantienen en modo `eval()` durante el entrenamiento, para que no actualicen sus estadísticas con el dataset nuevo.
- **Mejor modelo global.** Al terminar, se compara la mejor accuracy de validación de cada etapa y el ganador se guarda como `models/best_model.pth`.
- **Historial.** Las curvas de ambas etapas se concatenan en una sola gráfica, con una línea vertical que marca el inicio del fine-tuning.

## 5. Estructura del proyecto

```
Plant-Disease-Classification/
├── data/
│   ├── raw/                     # PlantVillage solo color
│   └── processed/
├── models/
│   ├── best_head.pth
│   ├── best_finetune.pth
│   ├── best_model.pth
│   └── training_history.pth
├── notebooks/                   # exploración y experimentos
├── results/
│   ├── plots/                   # NA
│   ├── classification_report.csv
│   ├── confusion_matrix.npy
│   ├── confusion_matrix.png
│   ├── loss_curves.png
│   └── accuracy_curves.png
├── src/
│   ├── __init__.py
│   ├── dataset.py               # lectura de datos, split, transforms y dataloaders
│   ├── model.py                 # ResNet-50 y descongelado de capas
│   ├── train.py                 # entrenamiento en dos etapas
│   ├── evaluate.py              # evaluación sobre el conjunto de prueba
│   ├── visualize_results.py     # matriz de confusión y curvas
│   └── utils.py                 # NA
├── .gitignore
├── README.md
└── requirements.txt
```

## 6. Cómo ejecutarlo

Todos los comandos se ejecutan desde la raíz del proyecto.

### 6.1 Instalar dependencias

pip install torch torchvision pandas numpy scikit-learn tqdm matplotlib seaborn pillow

### 6.2 Preparar los datos

Descarga PlantVillage y colócalo en `data/raw/PlantVillage/`, de modo que dentro estén directamente las 38 carpetas de clases solo color.

### 6.3 Ejecutar en orden

# 1. Crear las particiones train/validation/test
python -c "from src.dataset import split_dataset; split_dataset()"

# 2. (Opcional) verificar que los dataloaders funcionan
python -m src.dataset

# 3. Entrenar (transfer learning + fine-tuning)
python -m src.train

# 4. Evaluar en el conjunto de prueba
python -m src.evaluate

# 5. Generar gráficas
python -m src.visualize_results

### 6.4 Salidas generadas

| Archivo | Descripción |
|---|---|
| `models/best_head.pth` | Mejor modelo de la etapa 1 |
| `models/best_finetune.pth` | Mejor modelo de la etapa 2 |
| `models/best_model.pth` | Mejor modelo global |
| `models/training_history.pth` | Loss y accuracy por época |
| `results/classification_report.csv` | Precision, recall y F1 por clase |
| `results/confusion_matrix.npy` | Matriz de confusión |
| `results/confusion_matrix.png` | Matriz de confusión normalizada |
| `results/loss_curves.png` | Curvas de loss |
| `results/accuracy_curves.png` | Curvas de accuracy |


## 7. Notas


## 8. Resultados

completar pls

| Métrica | Valor |
|---|---|
| Accuracy en validación | _por completar_ |
| Accuracy en prueba | _por completar_ |

## 9. Autores
