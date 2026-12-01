from ultralytics import RTDETR

model = RTDETR("/Data3/Abhishek/new_work/experiments/baseline100/weights/best.pt")
metrics = model.val(data="coco.yaml", imgsz=640, batch=4, device=5)

print(metrics.results_dict)
