import torch
import torch.nn as nn


class MacronutrientMLP(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim=256,
        num_hidden_layers=2,
    ):
        """
        Multi-Layer Perceptron (MLP) model for predicting macronutrient values.

        Args:
            input_dim (int): Dimensionality of input features.
            output_dim (int): Number of output features (e.g., macronutrient values).
            hidden_dim (int): Number of units in each hidden layer.
            num_hidden_layers (int): Number of hidden layers in the network.
        """
        super().__init__()

        # Dynamically create hidden layers
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]

        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # Add the output layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        # Combine all layers
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        return self.model(x)