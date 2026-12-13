
from pathlib import Path

import numpy as np
import torch
import faiss
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# Project paths
ROOT = Path(__file__).resolve().parents[2]
FEATURE_FILE = ROOT / "data" / "processed" / "part_01_features.npz"
QUERY_IMAGE = Path("D:/test/test_damage.jpeg.png")

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load stored training features
data = np.load(FEATURE_FILE)
features = data["features"].astype("float32")
image_paths = data["image_paths"]
categories = data["categories"]

# Create FAISS index
faiss.normalize_L2(features)
index = faiss.IndexFlatIP(features.shape[1])
index.add(features)

# Load EfficientNet-B0
weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)
model.classifier = torch.nn.Identity()
model = model.to(device)
model.eval()

transform = weights.transforms()

# Load external test image
with Image.open(QUERY_IMAGE) as img:
    img = img.convert("RGB")
    image_tensor = transform(img).unsqueeze(0).to(device)

# Extract query features
with torch.no_grad():
    query_feature = model(image_tensor).cpu().numpy().astype("float32")

# Search similar images
faiss.normalize_L2(query_feature)
scores, indices = index.search(query_feature, 2)

print("\nTop 5 matching images:\n")

for score, idx in zip(scores[0], indices[0]):
    print("Image:", image_paths[idx])
    print("Category:", categories[idx])
    print("Similarity:", round(float(score), 4))
    print("-------------------")
