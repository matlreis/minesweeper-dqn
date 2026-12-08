import random
from collections import namedtuple, deque

import torch.nn as nn
import torch.nn.functional as F


Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


class ReplayMemory:
    """Memória contendo as transições mais recentes"""

    def __init__(self, capacity: int):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Guarda uma transição"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size: int):
        """Retorna um lote aleatório de transições"""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DQN(nn.Module):
    """CNN que recebe o tabuleiro e devolve um Q-valor por célula"""

    def __init__(self, in_channels: int = 10, hidden: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(hidden, 1, kernel_size=1)  # um Q-valor por célula

    def forward(self, x):
        x = x.float()
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return self.conv4(x).flatten(1)