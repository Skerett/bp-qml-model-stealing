from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
import torch

from src.models import ClassicalModel, ClassicalCNN, HybridMLP, HybridCNN
from src.common import ApiMode, VICTIMS_DIR


# Class for correct data check
class PredictRequest(BaseModel):
    image: List[float]

def format_prediction(probabilites, mode):
    if mode == ApiMode.HARD_LABEL:
        prediction = int(torch.argmax(probabilites).item())
        return {"prediction": prediction}
    elif mode == ApiMode.ROUNDED:
        rounded = [round(p, 2) for p in probabilites.tolist()]
        return {"prediction": rounded}
    elif mode == ApiMode.NOISY:
        noise = np.random.normal(0, 0.05, size=4)
        noisy_probs = np.clip(probabilites.numpy() + noise, 0, 1)
        noisy_probs = noisy_probs / noisy_probs.sum()
        return {"prediction": noisy_probs.tolist()}
    elif mode == ApiMode.CONFIDENCE_SCORE:
        return {"prediction": probabilites.tolist()}

# Instantiate api and model
app = FastAPI()
model = ClassicalModel()
modelCNN = ClassicalCNN()
hybridMLP = HybridMLP()
hybridCNN = HybridCNN()

# Load weights and pca
model.load_state_dict(torch.load(VICTIMS_DIR / "victim_model_mlp.pth", weights_only=True))
modelCNN.load_state_dict(torch.load(VICTIMS_DIR / "victim_model_cnn.pth", weights_only=True))
hybridMLP.load_state_dict(torch.load(VICTIMS_DIR / "victim_model_hybrid_mlp.pth", weights_only=True))
hybridCNN.load_state_dict(torch.load(VICTIMS_DIR / "victim_model_hybrid_cnn.pth", weights_only=True))
pca = joblib.load(VICTIMS_DIR / "pca.joblib")

model.eval()
modelCNN.eval()
hybridMLP.eval()
hybridCNN.eval()


def preprocess_pca(image: List[float]) -> torch.Tensor:
    image_array = np.array(image, dtype=np.float32).reshape(1, -1)
    if image_array.max() > 1.0:
        image_array = image_array / 255.0
    image_pca = pca.transform(image_array)
    return torch.tensor(image_pca, dtype=torch.float32)


def preprocess_image(image: List[float]) -> torch.Tensor:
    image_array = np.array(image, dtype=np.float32).reshape(1, 1, 28, 28)
    if image_array.max() > 1.0:
        image_array = image_array / 255.0
    return torch.tensor(image_array, dtype=torch.float32)


def run_prediction(target_model: torch.nn.Module, image_tensor: torch.Tensor, mode: ApiMode):
    with torch.no_grad():
        output = target_model(image_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
    return format_prediction(probabilites=probabilities, mode=mode)


# Endpoints
@app.post("/predict/mlp")
def predict_mlp(request: PredictRequest, mode: ApiMode = ApiMode.CONFIDENCE_SCORE):
    image_tensor = preprocess_pca(request.image)
    return run_prediction(model, image_tensor, mode)


@app.post("/predict/cnn")
def predict_cnn(request: PredictRequest, mode: ApiMode = ApiMode.CONFIDENCE_SCORE):
    image_tensor = preprocess_image(request.image)
    return run_prediction(modelCNN, image_tensor, mode)


@app.post("/predict/hybrid_mlp")
def predict_hybrid_mlp(request: PredictRequest, mode: ApiMode = ApiMode.CONFIDENCE_SCORE):
    image_tensor = preprocess_pca(request.image)
    return run_prediction(hybridMLP, image_tensor, mode)


@app.post("/predict/hybrid_cnn")
def predict_hybrid_cnn(request: PredictRequest, mode: ApiMode = ApiMode.CONFIDENCE_SCORE):
    image_tensor = preprocess_image(request.image)
    return run_prediction(hybridCNN, image_tensor, mode)
    