"""
This file loads a trained MLP model and a fitted scaler, prepares incoming
feature data, and runs inference to classify samples into classes A/B/C.
"""

import pandas as pd
import torch
import torch.nn as nn
import joblib

model = None
scaler = None

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def forward(self, x):
        return self.net(x)

def init():
    global model, scaler
    model = MLP()
    model.load_state_dict(torch.load("model.pt"))
    model.eval()

    scaler = joblib.load("scaler.save")

def prep_data(new_data: pd.DataFrame) -> torch.Tensor:
    X = new_data[[f"p{i:02d}" for i in range(1, 13)]]
    X = scaler.transform(X)
    return torch.tensor(X, dtype=torch.float32)

def classify(new_data: pd.DataFrame) -> list[str]:
    X = prep_data(new_data)
    with torch.no_grad():
        outputs = model(X)
        preds = torch.argmax(outputs, dim=1)

    class_map = {0: "A", 1: "B", 2: "C"}
    return [class_map[int(p)] for p in preds]
