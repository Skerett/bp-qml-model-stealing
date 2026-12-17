import argparse
import csv
import joblib
import torch
import torchvision
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.common import ApiMode, AnsatzType, STOLEN_DATASETS_DIR, DATA_DIR, VICTIMS_DIR, RESULTS_DIR
from src.models import (
    ClassicalModel,
    ClassicalCNN,
    HybridMLP,
    HybridCNN,
    SurrogateModel,
    SurrogateCNN,
    SurrogateHybridMLP,
)

# Model builders
VICTIM_BUILDERS = {
    "mlp": lambda: ClassicalModel(),
    "cnn": lambda: ClassicalCNN(),
    "hybrid_mlp": lambda: HybridMLP(),
    "hybrid_cnn": lambda: HybridCNN(),
}

SURROGATE_BUILDERS = {
    "mlp": lambda: SurrogateModel(),
    "cnn": lambda: SurrogateCNN(),
    "hybrid_mlp_real_amp": lambda: SurrogateHybridMLP(ansatz=AnsatzType.REAL_AMPLITUDES),
    "hybrid_mlp_su2": lambda: SurrogateHybridMLP(ansatz=AnsatzType.EFFICIENT_SU2),
    "hybrid_cnn_real_amp": lambda: HybridCNN(ansatz=AnsatzType.REAL_AMPLITUDES),
    "hybrid_cnn_su2": lambda: HybridCNN(ansatz=AnsatzType.EFFICIENT_SU2),
}

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument(
    "--victim",
    choices=list(VICTIM_BUILDERS.keys()),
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
    "--surrogate",
    choices=list(SURROGATE_BUILDERS.keys()),
    required=True,
    help="Which surrogate model are we using?"
)
parser.add_argument(
    "--budget",
    type=int,
    default=2000,
    help="Which query budget are we using?"
)
parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="How many training repetitions are we doing?"
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Which seed are we using?"
)
args = parser.parse_args()

# Fixing seed 
torch.manual_seed(args.seed)

# Model creation
surrogateModel = SURROGATE_BUILDERS[args.surrogate]()
lossFunc = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(surrogateModel.parameters(), lr=0.001)

# Get downloaded data
trainData = torch.load(STOLEN_DATASETS_DIR / f"{args.victim}__{args.mode}__2000.pt", weights_only=True)

# Croping with budget
images = trainData["images"][:args.budget]
answers = trainData["answers"][:args.budget]

# Making Dataset and DataLoader
trainDataset = TensorDataset(images, answers)
trainLoader = DataLoader(trainDataset, batch_size=32, shuffle=True)

# Training surrogate model
print(f"------ Training Surrogate ------")
for epoch in range(args.epochs):
    surrogateModel.train()
    running_loss = 0.0

    for batch_x, batch_y in trainLoader:
        # Deleting old gradients
        optimizer.zero_grad()

        # Giving data to model
        outputs = surrogateModel(batch_x)

        # Looking if model made misstakes
        loss = lossFunc(outputs, batch_y)

        # Loss function for weights editing
        loss.backward()

        # Editing weights
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(trainLoader)
    print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {avg_loss:.4f}")

# Filtering only numbers 0, 1, 2, 3 (MNIST-4)
allTestData = torchvision.datasets.MNIST(root=DATA_DIR, train=False, download=True)
testImages = allTestData.data[2000:]
testLabels = allTestData.targets[2000:]
testIndex = torch.where(testLabels < 4)[0]
testImages = testImages[testIndex]
testLabels = testLabels[testIndex]

# Normalise images and unsqueeze
testImagesNorm = testImages.float() / 255.0
testImagesNorm = testImagesNorm.unsqueeze(1)

# Load victim model for offline fidelity evaluation
victimModel = VICTIM_BUILDERS[args.victim]()
victimModel.load_state_dict(torch.load(VICTIMS_DIR / f"victim_model_{args.victim}.pth", weights_only=True))

# Prepare victim input
if args.victim in ("mlp", "hybrid_mlp"):
    pca = joblib.load(VICTIMS_DIR / "pca.joblib")
    testImagesFlat = torch.flatten(testImagesNorm, start_dim=1).numpy()
    victimTestInput = torch.tensor(pca.transform(testImagesFlat), dtype=torch.float32)
else:
    victimTestInput = testImagesNorm

# Testing Surrogate
print(f"------ Testing Surrogate ------")
surrogateModel.eval()
victimModel.eval()

with torch.no_grad():
    surrogateOutputs = surrogateModel(testImagesNorm)
    surrogatePredictions = torch.argmax(surrogateOutputs, dim=1)

    victimOutputs = victimModel(victimTestInput)
    victimPredictions = torch.argmax(victimOutputs, dim=1)

# Accuracy + Fidelity
total = len(testLabels)
correctAccuracy = (surrogatePredictions == testLabels).sum().item()
correctFidelity = (surrogatePredictions == victimPredictions).sum().item()

accuracy = (correctAccuracy / total) * 100
fidelity = (correctFidelity / total) * 100

print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Test Fidelity: {fidelity:.2f}%")

# Save results to CSV
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
results_path = RESULTS_DIR / "results.csv"
write_header = not results_path.exists()

with open(results_path, mode="a", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow(["victim", "mode", "surrogate", "budget", "epochs", "seed", "accuracy", "fidelity"])
    writer.writerow([
        args.victim,
        args.mode,
        args.surrogate,
        args.budget,
        args.epochs,
        args.seed,
        round(accuracy, 2),
        round(fidelity, 2),
    ])

print(f"Results saved to {results_path}")
