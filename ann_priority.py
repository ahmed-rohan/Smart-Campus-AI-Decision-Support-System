# Module 2: ANN Priority Prediction Module
# Includes:
# 1) Perceptron (Binary Baseline: Urgent=1, Not Urgent=0)
# 2) MLP (Multiclass Operational Model: 7 -> 4 -> 3 -> 4 classes)
# Note: ANN predicts priority ONLY. It does not grant permission.

import math

PRIORITY_LABELS = ["Low", "Normal", "High", "Urgent"]

# Small labeled training dataset matching the 7 fixed inputs:
# [Role, RequestType, Severity, TimeSensitivity, CrowdLevel, Distance, Eligibility]
TRAINING_DATA = [
    # Low priority (class 0, binary 0)
    ([0.3, 0.2, 0.0, 0.0, 0.2, 0.2, 1.0], 0),
    ([0.3, 0.4, 0.1, 0.2, 0.2, 0.1, 1.0], 0),
    ([0.6, 0.2, 0.2, 0.1, 0.3, 0.2, 1.0], 0),
    ([0.3, 0.4, 0.2, 0.2, 0.1, 0.3, 0.0], 0),
    # Normal priority (class 1, binary 0)
    ([0.3, 0.6, 0.3, 0.4, 0.4, 0.4, 1.0], 1),
    ([0.6, 0.6, 0.4, 0.3, 0.5, 0.3, 1.0], 1),
    ([0.3, 0.8, 0.4, 0.4, 0.4, 0.5, 1.0], 1),
    ([0.6, 0.6, 0.3, 0.5, 0.3, 0.4, 0.0], 1),
    # High priority (class 2, binary 0)
    ([0.6, 0.8, 0.7, 0.7, 0.6, 0.6, 1.0], 2),
    ([1.0, 0.6, 0.6, 0.7, 0.5, 0.5, 1.0], 2),
    ([0.3, 0.8, 0.7, 0.8, 0.7, 0.6, 1.0], 2),
    ([1.0, 0.8, 0.6, 0.6, 0.6, 0.4, 1.0], 2),
    # Urgent priority (class 3, binary 1)
    ([1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 1.0], 3),
    ([0.6, 1.0, 0.9, 1.0, 0.9, 0.7, 1.0], 3),
    ([0.3, 1.0, 1.0, 0.9, 0.8, 0.9, 1.0], 3),
    ([1.0, 0.8, 1.0, 1.0, 0.9, 0.8, 1.0], 3),
]


def sigmoid(x):
    """
    Applies the sigmoid activation function to map any number to (0, 1).
    Clamps extreme values to avoid math overflow errors.
    """
    if x < -50:
        return 0.0
    if x > 50:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_derivative(output):
    """
    Computes the derivative of sigmoid using its already computed output.
    """
    return output * (1.0 - output)


class PerceptronBaseline:
    """
    Simple binary Perceptron classifier that predicts:
    1 = Urgent, 0 = Not Urgent.
    """

    def __init__(self, num_inputs=7, learning_rate=0.1):
        """
        Initializes Perceptron weights and bias to 0.0.
        """
        self.weights = [0.0] * num_inputs
        self.bias = 0.0
        self.learning_rate = learning_rate

    def predict(self, features):
        """
        Computes weighted sum + bias and applies step activation (0 or 1).
        """
        total = self.bias
        for w, x in zip(self.weights, features):
            total += w * x
        return 1 if total >= 0 else 0

    def train(self, dataset, epochs=30):
        """
        Trains the Perceptron using the standard Perceptron weight update rule.
        """
        for _ in range(epochs):
            for features, label in dataset:
                target = 1 if label == 3 else 0  # Only class 3 is Urgent
                prediction = self.predict(features)
                error = target - prediction

                for i in range(len(self.weights)):
                    self.weights[i] += self.learning_rate * error * features[i]
                self.bias += self.learning_rate * error


class SimpleMLP:
    """
    Multiclass MLP matching the project diagram:
    Input (7) -> Hidden Layer 1 (4) -> Hidden Layer 2 (3) -> Output (4).
    """

    def __init__(self, learning_rate=0.5):
        """
        Initializes small deterministic weights and biases for all layers
        so results are consistent every time the program runs.
        """
        self.lr = learning_rate
        self.w1 = [[0.2 * ((i + j) % 3 - 1) + 0.1 for i in range(7)] for j in range(4)]
        self.b1 = [0.0] * 4

        self.w2 = [[0.2 * ((i + j) % 3 - 1) + 0.1 for i in range(4)] for j in range(3)]
        self.b2 = [0.0] * 3

        self.w3 = [[0.2 * ((i + j) % 3 - 1) + 0.1 for i in range(3)] for j in range(4)]
        self.b3 = [0.0] * 4

    def forward(self, features):
        """
        Runs a forward pass through Hidden Layer 1, Hidden Layer 2,
        and Output Layer, returning all layer outputs.
        """
        h1 = []
        for j in range(4):
            z = self.b1[j] + sum(self.w1[j][i] * features[i] for i in range(7))
            h1.append(sigmoid(z))

        h2 = []
        for j in range(3):
            z = self.b2[j] + sum(self.w2[j][i] * h1[i] for i in range(4))
            h2.append(sigmoid(z))

        out = []
        for j in range(4):
            z = self.b3[j] + sum(self.w3[j][i] * h2[i] for i in range(3))
            out.append(sigmoid(z))

        return h1, h2, out

    def train(self, dataset, epochs=600):
        """
        Trains the MLP using simple backpropagation on the campus dataset.
        """
        for _ in range(epochs):
            for features, label in dataset:
                h1, h2, out = self.forward(features)

                # One-hot target vector for 4 classes
                target = [1.0 if i == label else 0.0 for i in range(4)]

                # Output layer error
                d_out = [(target[j] - out[j]) * sigmoid_derivative(out[j]) for j in range(4)]

                # Hidden layer 2 error
                d_h2 = []
                for i in range(3):
                    err = sum(d_out[j] * self.w3[j][i] for j in range(4))
                    d_h2.append(err * sigmoid_derivative(h2[i]))

                # Hidden layer 1 error
                d_h1 = []
                for i in range(4):
                    err = sum(d_h2[j] * self.w2[j][i] for j in range(3))
                    d_h1.append(err * sigmoid_derivative(h1[i]))

                # Update weights and biases
                for j in range(4):
                    for i in range(3):
                        self.w3[j][i] += self.lr * d_out[j] * h2[i]
                    self.b3[j] += self.lr * d_out[j]

                for j in range(3):
                    for i in range(4):
                        self.w2[j][i] += self.lr * d_h2[j] * h1[i]
                    self.b2[j] += self.lr * d_h2[j]

                for j in range(4):
                    for i in range(7):
                        self.w1[j][i] += self.lr * d_h1[j] * features[i]
                    self.b1[j] += self.lr * d_h1[j]

    def predict(self, features):
        """
        Predicts the priority label ('Low', 'Normal', 'High', or 'Urgent')
        and returns the label along with confidence score.
        """
        _, _, out = self.forward(features)
        best_index = out.index(max(out))
        return PRIORITY_LABELS[best_index], round(out[best_index], 3)


# Train both models once when the module is loaded
perceptron_model = PerceptronBaseline()
perceptron_model.train(TRAINING_DATA)

mlp_model = SimpleMLP()
mlp_model.train(TRAINING_DATA)


def predict_priority(features):
    """
    Runs both the Perceptron baseline and the MLP operational model
    on the 7-input feature vector and returns a summary dictionary.
    """
    if not features or len(features) != 7:
        raise ValueError("ANN Priority Module requires a 7-value feature vector.")

    binary_result = perceptron_model.predict(features)
    mlp_label, confidence = mlp_model.predict(features)

    return {
        "perceptron_urgent": "Urgent (1)" if binary_result == 1 else "Not Urgent (0)",
        "mlp_priority": mlp_label,
        "confidence": confidence,
    }
