from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="/Users/eryuksel/Documents/fracture-1/data.yaml",
    epochs=20,
    imgsz=640,
    batch=16,
    device="mps",
    project="/Users/eryuksel/Documents/fracture_model",
    name="kirik_tespit"
)