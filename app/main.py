import io, json, os
import torch, torchvision
import torchvision.transforms as T
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI()

classes = json.load(open(os.path.join(BASE, "classes.json")))
model = torchvision.models.resnet50()
model.fc = torch.nn.Linear(2048, len(classes))
model.load_state_dict(torch.load(os.path.join(BASE, "model.pt"), map_location="cpu"))
model.eval()

# Must be identical to the test-time transform used in training.
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@app.get("/accuracy")
def accuracy():
    # metrics.json is written by the training notebook and packaged in the image
    return json.load(open(os.path.join(BASE, "metrics.json")))


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="not a valid image")
    with torch.no_grad():
        p = torch.softmax(model(tf(img).unsqueeze(0)), 1)[0]
    i = int(p.argmax())
    return {"label": classes[i], "confidence": float(p[i])}
