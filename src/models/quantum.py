import pennylane as qml 
from pennylane.qnn.torch import TorchLayer
import torch
from src.common import AnsatzType

def create_quantum_layer(n_qubits=4, n_layers=3, ansatz : AnsatzType = AnsatzType.REAL_AMPLITUDES):
    device = qml.device("default.qubit", wires=n_qubits)
    if ansatz == AnsatzType.REAL_AMPLITUDES:
        n_rotations = 1 
    elif ansatz == AnsatzType.EFFICIENT_SU2:
        n_rotations = 2
    else:
        raise ValueError(f"Unknown ansatz: {ansatz}")

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AmplitudeEmbedding(features=inputs, wires=range(n_qubits), normalize=True)

        for layer in range(n_layers):
            for qubit in range(n_qubits):
                qml.RY(weights[layer, qubit, 0], wires=qubit)
                if ansatz == AnsatzType.EFFICIENT_SU2:
                    qml.RZ(weights[layer, qubit, 1], wires=qubit)
            for qubit in reversed(range(n_qubits - 1)):
                qml.CNOT(wires=[qubit, qubit+1])

        for qubit in range(n_qubits):
            qml.RY(weights[n_layers, qubit, 0], wires=qubit)
            if ansatz == AnsatzType.EFFICIENT_SU2:
                qml.RZ(weights[n_layers, qubit, 1], wires=qubit)

        return [qml.expval(qml.PauliZ(qubit)) for qubit in range(n_qubits)]

    weight_shapes = {"weights": (n_layers + 1, n_qubits, n_rotations)}
    return TorchLayer(circuit, weight_shapes)

if __name__ == "__main__":
    real_amp_layer = create_quantum_layer(ansatz=AnsatzType.REAL_AMPLITUDES)
    efficient_su2_layer = create_quantum_layer(ansatz=AnsatzType.EFFICIENT_SU2)
    real_amp_result = real_amp_layer(torch.randn(2,16))
    efficient_su2_result = efficient_su2_layer(torch.randn(2,16))

    print(f"Using Real Amplitude circuit:")
    print(real_amp_result.shape)
    print(real_amp_result)

    print(f"Using Efficient SU2 circuit:")
    print(efficient_su2_result.shape)
    print(efficient_su2_result)
    