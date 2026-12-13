
from pathlib import Path
import numpy as np
import faiss

ROOT = Path(__file__).resolve().parents[2]
FEATURE_FILE = ROOT / "data" / "processed" / "part_01_features.npz"

data = np.load(FEATURE_FILE)

features = data["features"].astype("float32")
image_paths = data["image_paths"]
categories = data["categories"]

# Normalize feature vectors
faiss.normalize_L2(features)

# Create FAISS index
dimension = features.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(features)

print("FAISS index created!")
print("Total images:", index.ntotal)

# Test: use first image as query
query = features[0:1].copy()

scores, indices = index.search(query, 5)

print("\nTop 5 matching images:")

for score, idx in zip(scores[0], indices[0]):
    print(f"Image: {image_paths[idx]}")
    print(f"Category: {categories[idx]}")
    print(f"Similarity: {score:.4f}")
    print("-------------------")
