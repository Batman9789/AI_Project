
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# Project root
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "raw" / "part_01"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load pretrained EfficientNet-B0
weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)

# Remove classification layer to get 1280 features
model.classifier = torch.nn.Identity()
model = model.to(device)
model.eval()

transform = weights.transforms()

features = []
image_paths = []
categories = []

# Read normal and damaged images
for category in ["normal", "damaged"]:
    folder = DATA_DIR / category

    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                image_tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                feature = model(image_tensor)

            features.append(feature.cpu().numpy()[0])
            image_paths.append(str(path.relative_to(ROOT)))
            categories.append(category)

            print("Processed:", path.name)

        except Exception as error:
            print("Failed:", path.name, error)

if features:
    np.savez_compressed(
        OUTPUT_DIR / "part_01_features.npz",
        features=np.array(features),
        image_paths=np.array(image_paths),
        categories=np.array(categories)
    )

    print("\nFeature extraction completed!")
    print("Total images:", len(features))
    print("Feature shape:", np.array(features).shape)
else:
    print("No images processed. Check your folders.")
