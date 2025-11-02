"""Neural network model for Super Tic Tac Toe position evaluation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple

class SuperTTTNetwork(nn.Module):
    """
    Neural network for Super Tic Tac Toe.
    Outputs policy (move probabilities) and value (position evaluation).
    """
    
    def __init__(self, hidden_size=256):
        super(SuperTTTNetwork, self).__init__()
        
        # Input: 9x9 board with 3 channels (empty, X, O)
        input_size = 9 * 9 * 3
        
        # Shared layers
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        
        # Policy head (outputs move probabilities)
        self.policy_fc = nn.Linear(hidden_size, hidden_size // 2)
        self.policy_out = nn.Linear(hidden_size // 2, 81)  # 81 possible positions
        
        # Value head (outputs position evaluation)
        self.value_fc = nn.Linear(hidden_size, hidden_size // 4)
        self.value_out = nn.Linear(hidden_size // 4, 1)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
    
    def forward(self, x):
        """Forward pass through the network."""
        # Shared layers with ReLU activation
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        
        # Policy head
        policy = F.relu(self.policy_fc(x))
        policy = self.policy_out(policy)
        policy = F.softmax(policy, dim=1)
        
        # Value head
        value = F.relu(self.value_fc(x))
        value = torch.tanh(self.value_out(value))
        
        return policy, value
    
    def board_to_input(self, board_state) -> torch.Tensor:
        """
        Convert board state to neural network input.
        Creates 3 channels: empty, X positions, O positions.
        """
        # Get 9x9 board array
        board_array = board_state.to_array()
        
        # Create 3 channels
        empty_channel = (board_array == 0).astype(float)
        x_channel = (board_array == 1).astype(float)
        o_channel = (board_array == 2).astype(float)
        
        # Stack channels and flatten
        input_array = np.stack([empty_channel, x_channel, o_channel], axis=0)
        input_array = input_array.flatten()
        
        # Convert to tensor
        input_tensor = torch.FloatTensor(input_array).unsqueeze(0).to(self.device)
        return input_tensor
    
    def predict(self, board_state) -> Tuple[np.ndarray, float]:
        """
        Predict policy and value for a board state.
        Returns: (policy_array, value_scalar)
        """
        self.eval()
        with torch.no_grad():
            input_tensor = self.board_to_input(board_state)
            policy, value = self.forward(input_tensor)
            
            policy_array = policy.cpu().numpy()[0]
            value_scalar = value.cpu().item()
            
            return policy_array, value_scalar
    
    def save_model(self, path: str):
        """Save model weights."""
        torch.save(self.state_dict(), path)
    
    def load_model(self, path: str):
        """Load model weights."""
        self.load_state_dict(torch.load(path, map_location=self.device))
        self.eval()
