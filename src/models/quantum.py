import pennylane as qml 
from pennylane.qnn.torch import TorchLayer
import torch

def create_real_amp_layer(n_qubits=4, n_layers=3):
    device = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AmplitudeEmbedding(features=inputs, wires=range(n_qubits), normalize=True)

        for layer in range(n_layers):
            for qubit in range(n_qubits):
                qml.RY(weights[layer, qubit], wires=qubit)
            for qubit in reversed(range(n_qubits - 1)):
                qml.CNOT(wires=[qubit, qubit+1])

        for qubit in range(n_qubits):
            qml.RY(weights[n_layers, qubit], wires=qubit)

        return [qml.expval(qml.PauliZ(qubit)) for qubit in range(n_qubits)]

    weight_shapes = {"weights": (n_layers + 1, n_qubits)}
    return TorchLayer(circuit, weight_shapes)


if __name__ == "__main__":
    layer = create_real_amp_layer()
    result = layer(torch.randn(2,16))
    print(result.shape)
    print(result)