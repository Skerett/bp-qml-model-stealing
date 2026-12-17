import torch
import torch.nn as nn


# konvoluční neuronové sítě, amplitude encoding https://mqt-bench.app/
class ClassicalModel(nn.Module):
    # Initialize layers
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(8, 16)
        self.layer2 = nn.Linear(16, 4)

    # Describing data flow
    def forward(self, x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        return x

# Attackers surrogate model without PCA
class SurrogateModel(nn.Module):
    # Initialize layers
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(28 * 28, 32)
        self.layer2 = nn.Linear(32, 4)

    # Describing data flow
    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        return x

# Convulation neural network
class ClassicalCNN(nn.Module):
    # Initialize layers
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.layer2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.layer3 = nn.Linear(784, 16)
        self.layer4 = nn.Linear(16, 4)

    # Describing data flow
    def forward(self, x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2)
        x = self.layer2(x)
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2)
        x = torch.flatten(x, start_dim=1)
        x = self.layer3(x)
        x = torch.relu(x)
        x = self.layer4(x)
        return x

# Attackers CNN
class SurrogateCNN(nn.Module):
    # Initialize layers
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.layer2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.layer3 = nn.Linear(1568, 64)
        self.layer4 = nn.Linear(64, 4)

    # Describing data flow
    def forward(self, x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2)
        x = self.layer2(x)
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2)
        x = torch.flatten(x, start_dim=1)
        x = self.layer3(x)
        x = torch.relu(x)
        x = self.layer4(x)
        return x

if __name__ == "__main__":
    classicalModel = ClassicalModel()
    modelCNN = ClassicalCNN()

    # Random testing sample
    dummy_input = torch.randn(1, 8)
    dummyCNN_input = torch.randn(1, 1, 28, 28)

    # Sending it to model
    output = classicalModel(dummy_input)
    outputCNN = modelCNN(dummyCNN_input)

    print(f"Classical:")
    print(f"Input:  {dummy_input.shape}")
    print(f"Output: {output.shape}")
    print(f"Logits: {output}")

    print(f"CNN:")
    print(f"Input:  {dummyCNN_input.shape}")
    print(f"Output: {outputCNN.shape}")
    print(f"Logits: {outputCNN}")
