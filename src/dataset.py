from pathlib import Path  #para definir las rutas
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# definir las rutas de los directorios del proyecto y de los datos
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "PlantVillage"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# definir constantes para la normalizacion de imagenes y el tamaño de los lotes
RANDOM_STATE = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 32

# obtenemos la informacion del dataset y la devolvemos en un DataFrame de pandas junto con la lista de clases
def load_dataset_info():
    records = []
    # carptas
    classes = sorted([folder.name for folder in DATA_DIR.iterdir() if folder.is_dir()])
    # indices
    class_to_idx = {class_name: idx for idx, class_name in enumerate(classes)}
    # recorrer carpetas y archivos
    for class_name in classes:
        folder = DATA_DIR / class_name

        for image_path in folder.iterdir():
            # Solo procesar archivos de imagen
            if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                # Agregar registro al dataset
                records.append({
                    "filepath": str(image_path.relative_to(PROJECT_DIR)),
                    "class_name": class_name,
                    "label": class_to_idx[class_name]
                })
                # Agregar registro al dataset

    # Crear DataFrame y devolverlo junto con la lista de clases
    df = pd.DataFrame(records)
    return df, classes



# division de datoset en train, validation y test
# se crearan directorios y archivos CSV con las particiones no se hara el analisis directo (dont worry its going to be okey)

def split_dataset():
    df, classes = load_dataset_info()
    # 70% entrenamiento y 30% restante
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )
    # el 30% restante se divide en 15% validacion y 15% prueba
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["label"]
    )
    # crear directorio de salida si no existe
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Guardar las particiones en archivos CSV
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    # resumen de la division del dataset
    print("\nParticion del dataset en Train, Validation y Test")

    print("numero de clases:", len(classes))
    print("total de imagenes:", len(df))

    print("\nentrenamiento:", len(train_df))
    print("validacion:", len(val_df))
    print("prueba:", len(test_df))

    print("\ndistribucion por conjunto:")
    print("it's fine ;)")

    # Crear resumen de la distribucion obtenida en cada conjunto de datos
    summary = pd.DataFrame({
        "Train": train_df["class_name"].value_counts(),
        "Validation": val_df["class_name"].value_counts(),
        "Test": test_df["class_name"].value_counts()
    }).fillna(0).astype(int)

    print(summary.to_string())

    print("\nListo :D ! Los archivos CSV se han guardado en:", OUTPUT_DIR)



# transformaciones de imagen para entrenamiento y evaluacion

def get_transforms():
    train_transform = transforms.Compose([
        # definimos transformaciones
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        # modifica el color de las imagenes
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),

        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    # regresar los valores obtenidos
    return train_transform, eval_transform



# crear un dataset personalizado para PyTorch que cargue las imagenes y etiquetas desde los archivos CSV generados
class PlantDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # obtener informacion de la imagen
        image_path = PROJECT_DIR / self.data.iloc[index]["filepath"]
        label = int(self.data.iloc[index]["label"])
        # abrir imagen y convertirla a RGB
        image = Image.open(image_path).convert("RGB")
        # aplicar transformaciones
        if self.transform:
            image = self.transform(image)
        return image, label



# Crear datoloaders para entrenamiento, validacion y prueba

# funciona para cargar los datos en lotes y optimizar el entrenamiento del modelo
def create_dataloaders(batch_size=BATCH_SIZE):
    train_transform, eval_transform = get_transforms()
    # Crear datasets
    train_dataset = PlantDataset(OUTPUT_DIR / "train.csv", transform=train_transform)

    val_dataset = PlantDataset(OUTPUT_DIR / "validation.csv", transform=eval_transform)

    test_dataset = PlantDataset(OUTPUT_DIR / "test.csv", transform=eval_transform)

    # Detectar GPU (puede que de problemas revisa bien si cuentas con GPU >:|) 
    pin_memory = torch.cuda.is_available()

    # Crear dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


# verificar que los dataloaders funcionen correctamente cargando un lote de datos y mostrando su forma y tipo
def test_dataloaders():
    train_loader, val_loader, test_loader = create_dataloaders()
    images, labels = next(iter(train_loader))

    print("\nverificacion de lote de datos")

    print("Forma de las imagenes:", images.shape)
    print("Forma de las etiquetas:", labels.shape)
    print("Tipo de imagen:", images.dtype)
    print("Tipo de etiqueta:", labels.dtype)

    print("\nCantidad de lotes:")
    print("Train:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Test:", len(test_loader))

    print("\nPrimera etiqueta:", labels[0].item())
    print("\nLos dataloaders funcionan correctamente. Todo listo :D !")


# finalmente :p , ejecutar la funcion de prueba si este archivo se ejecuta directamente

if __name__ == "__main__":
    test_dataloaders()
