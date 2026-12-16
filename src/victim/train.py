import torch
import torch.nn as nn
import joblib
import argparse

from src.common import VICTIMS_DIR
from src import data as myDataset
from src.models import ClassicalModel, ClassicalCNN, HybridMLP, HybridCNN

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["mlp", "cnn", "hybrid_mlp", "hybrid_cnn"],
    default="mlp",
    help="Which type of model we are training?",
)
args = parser.parse_args()

# Resouces
if args.model == "mlp":
    trainLoader, testLoader, pca = myDataset.getDataLoaders(use_pca=True)
    model = ClassicalModel()
elif args.model == "cnn":
    trainLoader, testLoader, pca = myDataset.getDataLoaders(use_pca=False)
    model = ClassicalCNN()
elif args.model == "hybrid_mlp":
    trainLoader, testLoader, pca = myDataset.getDataLoaders(use_pca=True)
    model = HybridMLP()
elif args.model == "hybrid_cnn":
    trainLoader, testLoader, pca = myDataset.getDataLoaders(use_pca=False)
    model = HybridCNN()
lossFunc = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 5

print(f"------ Training ------")
for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for batch_x, batch_y in trainLoader:
        # Deleting old gradients
        optimizer.zero_grad()

        # Giving data to model
        outputs = model(batch_x)

        # Looking if model made misstakes
        loss = lossFunc(outputs, batch_y)

        # Loss function for weights editing
        loss.backward()

        # Editing weights
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(trainLoader)
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

    print(f"------ Testing ------")
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in testLoader:
            outputs = model(batch_x)

            # Selecting the most likely prediction
            predictions = torch.argmax(outputs, dim=1)

            # Verification of results
            correct += (predictions == batch_y).sum().item()
            total += len(batch_y)

    accuracy = (correct / total) * 100
    print(f"Test Accuracy: {accuracy:.2f}%")

# Path
VICTIMS_DIR.mkdir(parents=True, exist_ok=True)

# Saving model weights
torch.save(model.state_dict(), VICTIMS_DIR / f"victim_model_{args.model}.pth")

if pca is not None:
    # Saving PCA
    joblib.dump(pca, VICTIMS_DIR / "pca.joblib")
