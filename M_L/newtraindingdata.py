import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# CSV_PATH   = "path_to_your.csv"
# TARGET_COL = "label"            
BATCH_SIZE = 128
EPOCHS     = 25
LR         = 1e-3
SEED       = 42
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        hidden = 128
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden//2, num_classes if num_classes > 2 else 1)
        )
    def forward(self, x): return self.net(x)



ckpt = torch.load("best_model.pt", map_location=DEVICE, weights_only=False)
model = MLP(ckpt["in_features"], ckpt["num_classes"]).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

# Prepare a new batch (must match training preprocessing)
new_df = pd.read_csv("new_data.csv")
# Rebuild full column frame with training columns (missing -> 0)
full_cols = ckpt["columns"]
cat_candidate_cols = [c for c in full_cols if c not in new_df.columns]  # rough
new_df = pd.get_dummies(new_df, drop_first=False)
for c in full_cols:
    if c not in new_df.columns:
        new_df[c] = 0.0
new_df = new_df[full_cols].astype(np.float32).values

num_mask = ckpt["num_mask"]
# apply saved scaler
new_df[:, num_mask] = (new_df[:, num_mask] - ckpt["scaler_mean"]) / ckpt["scaler_scale"]

with torch.no_grad():
    xb = torch.from_numpy(new_df).to(DEVICE)
    logits = model(xb)
    if ckpt["num_classes"] == 2:
        probs = torch.sigmoid(logits).view(-1).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        print("probs:", probs, "preds:", preds)
    else:
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        print("preds:", preds, "probs:", probs.max(axis=1))
