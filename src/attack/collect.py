import torch
import requests
import torchvision
import argparse

from src.common import ApiMode, STOLEN_DATASETS_DIR, DATA_DIR

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument(
    "--victim",
    choices=["mlp", "cnn", "hybrid_mlp", "hybrid_cnn"],
    required=True,
    help="Which type of model we are stealing?",
)
parser.add_argument(
    "--mode",
    choices=[m.value for m in ApiMode],
    required=True,
    help="Which api mode are we using?"
)
parser.add_argument(
    "--budget",
    type=int,
    default=2000
)
args = parser.parse_args()

# Download input data and crop with budget
queryImages = torchvision.datasets.MNIST(root=DATA_DIR, train=False, download=True).data[:args.budget]

# Session prep
session = requests.Session()
stolenImages = []
stolenAnswers = []

# Sending requests to victim
for image in queryImages:
    imgFlatten = image.float().flatten().tolist()
    response =  session.post(f"http://localhost:8000/predict/{args.victim}?mode={args.mode}", json={"image": imgFlatten})
    response.raise_for_status()
    prediction = response.json()["prediction"]
    stolenImages.append(imgFlatten)
    stolenAnswers.append(prediction)

# Transforming to tensor
target_dtype = torch.long if args.mode == ApiMode.HARD_LABEL else torch.float32
stolenImages = torch.tensor(stolenImages, dtype=torch.float32)
stolenAnswers = torch.tensor(stolenAnswers, dtype=target_dtype)

# Normalise images and reshape
stolenImagesNorm = stolenImages.float() / 255.0
stolenImagesReshaped = stolenImagesNorm.reshape(-1, 1, 28, 28)

STOLEN_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
save_path = STOLEN_DATASETS_DIR / f"{args.victim}__{args.mode}__{args.budget}.pt"
torch.save(
    {
        "images": stolenImagesReshaped,
        "answers": stolenAnswers,
        "victim": args.victim,
        "mode": args.mode,
        "budget": args.budget,
    },
    save_path,
)
print(f"Saved {len(stolenAnswers)} samples to {save_path}")