import torch
import torch.nn as nn
from torchvision import models

# Check GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# Load pretrained EfficientNet-B0
weights = models.EfficientNet_B0_Weights.DEFAULT

model = models.efficientnet_b0(weights=weights)

# Remove classification layer
model.classifier = nn.Identity()

# Move model to GPU
model = model.to(device)

# Evaluation mode
model.eval()

# Test image feature extraction
dummy_image = torch.randn(1, 3, 224, 224).to(device)

with torch.no_grad():
    features = model(dummy_image)

print("Model:", "EfficientNet-B0")
print("Feature shape:", features.shape)
print("GPU:", torch.cuda.get_device_name(0))

print("EfficientNet-B0 is working!")