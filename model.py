import torch
import torch.nn as nn
import torch.nn.functional as F
from config import CONFIG


class DuelingDQN(nn.Module):
    def __init__(self, n_features, n_actions=3):
        super().__init__()
        W = CONFIG["WINDOW_SIZE"]
        hidden = CONFIG["HIDDEN_DIM"]

        self.conv1 = nn.Conv1d(n_features, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.fc = nn.Linear(64 * W, hidden)
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, x):
        x = x.permute(0, 2, 1).float()   # (B, W, F) -> (B, F, W)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.flatten(1)
        x = F.relu(self.fc(x))
        v = self.value(x)
        a = self.advantage(x)
        return v + (a - a.mean(dim=1, keepdim=True))
