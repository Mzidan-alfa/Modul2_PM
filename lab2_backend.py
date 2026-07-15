# ==========================================
# LAB 2 - Backend: FastAPI Deteksi
# Jalankan: uvicorn lab2_backend:app --reload --port 8000
# ==========================================

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import numpy as np
import cv2
import io
from PIL import Image

app = FastAPI(title="Lab 2: Object Detection API")

# Konfigurasi
NUM_CLASSES = 3  # background + person + bicycle
CLASS_NAMES = {0: "background", 1: "person", 2: "bicycle"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Muat Model (Menggunakan file .pth dari Colab)
print("Memuat model Faster R-CNN...")
model = fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

try:
    model.load_state_dict(torch.load("lab1_fasterrcnn_voc.pth", map_location=DEVICE))
    print("✅ Model berhasil dimuat dari lab1_fasterrcnn_voc.pth")
except FileNotFoundError:
    print("❌ ERROR: File lab1_fasterrcnn_voc.pth tidak ditemukan!")
    print("Silakan download file ini dari Google Colab dan taruh di folder ini.")

model.to(DEVICE)
model.eval()

@app.get("/")
def root():
    return {"message": "API Aktif. Kirim POST ke /detect_image"}

@app.post("/detect_image")
async def detect_image(file: UploadFile = File(...)):
    """Menerima gambar, mendeteksi objek, mengembalikan gambar ber-annotasi."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return {"error": "Gagal membaca gambar"}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = T.ToTensor()(img_rgb).unsqueeze(0).to(DEVICE)

    # Inferensi
    with torch.no_grad():
        outputs = model(img_tensor)[0]

    # Gambar bounding box
    for box, label, score in zip(outputs["boxes"], outputs["labels"], outputs["scores"]):
        if score > 0.5:  # Threshold
            x1, y1, x2, y2 = box.cpu().numpy()
            color = (0, 255, 0) if label.item() == 1 else (255, 0, 0) # Hijau=Person, Merah=Bicycle
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            text = f"{CLASS_NAMES[label.item()]} {score:.2f}"
            cv2.putText(img, text, (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Encode ke JPG untuk dikembalikan
    _, img_encoded = cv2.imencode(".jpg", img)
    return StreamingResponse(io.BytesIO(img_encoded.tobytes()), media_type="image/jpeg")