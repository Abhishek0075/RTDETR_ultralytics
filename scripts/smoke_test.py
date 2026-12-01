import torch

from ultralytics import RTDETR

model = RTDETR("/Data3/Abhishek/new_work/ultralytics/ultralytics/cfg/models/rt-detr/rtdetr-l-bam.yaml")

x = torch.randn(1, 3, 640, 640)

with torch.no_grad():
    output = model.model(x)

print("Forward pass successful")
