
from pathlib import Path

# Ruta del dataset
DATA_DIR = Path("data/raw/PlantVillage")

def inspect_dataset():

    if not DATA_DIR.exists():
        print("ERROR: No se encontró el dataset.")
        print("Verifica la ubicación de la carpeta.")
        return

    # Obtener las carpetas de las clases
    classes = sorted([
        folder.name
        for folder in DATA_DIR.iterdir()
        if folder.is_dir()
    ])

    print("Número de clases:", len(classes))
    print("\nClases encontradas:")

    total_images = 0

    for class_name in classes:

        folder = DATA_DIR / class_name

        images = [
            file for file in folder.iterdir()
            if file.suffix.lower() in
            [".jpg", ".jpeg", ".png"]
        ]

        total_images += len(images)

        print(f"{class_name}: {len(images)} imágenes")

    print("\nTotal de imágenes:", total_images)


if __name__ == "__main__":
    inspect_dataset()
