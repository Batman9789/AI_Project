
from pathlib import Path
from PIL import Image

normal_path = Path("data/raw/part_01/normal")
damaged_path = Path("data/raw/part_01/damaged")

folders = {
    "Normal": normal_path,
    "Damaged": damaged_path
}

for category, folder in folders.items():
    print(f"\n{category} Images:")

    for image_path in folder.iterdir():
        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            try:
                with Image.open(image_path) as img:
                    img.verify()
                print(f"Loaded: {image_path.name}")
            except Exception as e:
                print(f"Error: {image_path.name} - {e}")
