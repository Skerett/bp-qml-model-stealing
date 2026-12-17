import torch
import torch.nn as nn
from src.common import AnsatzType
from src.models.quantum import create_quantum_layer

# Hybrid with PCA
class HybridMLP(nn.Module):
    # Initialize layers
    def __init__(self, ansatz: AnsatzType = AnsatzType.REAL_AMPLITUDES):
        super().__init__()
        self.layer1 = nn.Linear(8, 16)
        self.layer2 = create_quantum_layer(ansatz=ansatz)
        self.layer3 = nn.Linear(4, 4)

    # Describing data flow
    def forward(self, x):
        x = self.layer1(x)
        x = torch.tanh(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x

# Attackers HybridMLP without PCA 
class SurrogateHybridMLP(nn.Module):
    # Initialize layers
    def __init__(self, ansatz: AnsatzType = AnsatzType.REAL_AMPLITUDES):
        super().__init__()
        self.layer1 = nn.Linear(28 * 28, 32)
        self.layer2 = nn.Linear(32, 16)
        self.layer3 = create_quantum_layer(ansatz=ansatz)
        self.layer4 = nn.Linear(4, 4)

    # Describing data flow
    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        x = torch.tanh(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

# Hybrid convulation neural network
class HybridCNN(nn.Module):
    # Initialize layers
    def __init__(self, ansatz: AnsatzType = AnsatzType.REAL_AMPLITUDES):
        super().__init__()
        self.layer1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.layer2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.layer3 = nn.Linear(784, 16)
        self.layer4 = create_quantum_layer(ansatz=ansatz)
        self.layer5 = nn.Linear(4, 4)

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
        x = torch.tanh(x)
        x = self.layer4(x)
        x = self.layer5(x)
        return x

if __name__ == "__main__":
    hybridMLP = HybridMLP()
    hybridCNN = HybridCNN()
    hybridMLP_eff_su2 = HybridMLP(ansatz=AnsatzType.EFFICIENT_SU2)
    hybridCNN_eff_su2 = HybridCNN(ansatz=AnsatzType.EFFICIENT_SU2)

    resultMLP = hybridMLP(torch.rand(2, 8))
    resultCNN = hybridCNN(torch.rand(2, 1, 28, 28))
    resultMLP_eff_su2 = hybridMLP_eff_su2(torch.rand(2, 8))
    resultCNN_eff_su2 = hybridCNN_eff_su2(torch.rand(2, 1, 28, 28))

    print(f"Real Amplitudes circuit:")
    print(f"MLP:", resultMLP.shape, resultMLP)
    print(f"CNN:", resultCNN.shape, resultCNN)
    print(f"")
    print(f"Efficient SU2 circuit:")
    print(f"MLP:", resultMLP_eff_su2.shape, resultMLP_eff_su2)
    print(f"CNN:", resultCNN_eff_su2.shape, resultCNN_eff_su2)