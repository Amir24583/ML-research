# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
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

# Set the path to the file you'd like to load
file_path = "Breast_cancer_dataset.csv"

# Load the latest version
df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "wasiqaliyasir/breast-cancer-dataset",
  file_path,
  # Provide any additional arguments like 
  # sql_query or pandas_kwargs. See the 
  # documenation for more information:
  # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
)

print("First 5 records:", df.head())

# CSV_PATH   = "path_to_your.csv"
# TARGET_COL = "label"            
BATCH_SIZE = 128
EPOCHS     = 25
LR         = 1e-3
SEED       = 42
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"




torch.manual_seed(SEED)
np.random.seed(SEED)

y_raw = df["diagnosis"]
X_raw = df.drop(columns=["diagnosis", "id", "Unnamed: 32"])



print(X_raw.shape, y_raw.shape)
print(X_raw.head())
# Auto-detect categorical vs numeric columns
cat_cols = X_raw.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()

# One-hot encode categoricals (keeps numeric as-is)
X = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)

# Encode target: if it's text/categorical, factorize; if numeric already, use it
if y_raw.dtype == "O" or str(y_raw.dtype).startswith("category"):
    y_vals, y_index = pd.factorize(y_raw)  # classes in y_index
else:
    y_vals = y_raw.values
    y_index = pd.Index(sorted(pd.unique(y_vals)))

num_classes = len(pd.unique(y_vals))
is_binary   = (num_classes == 2)

X_train, X_val, y_train, y_val = train_test_split(
    X.values.astype(np.float32),
    y_vals.astype(np.int64),
    test_size=0.2,
    random_state=SEED,
    stratify=y_vals
)

# print(X_train.shape, y_train.shape)
# print(X_val.shape, y_val.shape)

# 2) Scale numeric features only ---------------------------------------------
scaler = StandardScaler(with_mean=True, with_std=True)
# Fit on train numeric columns only, but we need to apply over full one-hot matrix.
# Build a mask for original numeric columns in the new one-hot matrix.
X_cols = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False).columns
num_mask = np.array([col in num_cols for col in X_cols], dtype=bool)

# Fit scaler on numeric slices
scaler.fit(X_train[:, num_mask])

print(scaler.mean_, scaler.scale_)

def apply_scaler(M):
    M = M.copy()
    M[:, num_mask] = scaler.transform(M[:, num_mask])
    return M

X_train = apply_scaler(X_train)
X_val   = apply_scaler(X_val)

# 3) Torch Dataset/DataLoader ------------------------------------------------
class CSVDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = CSVDataset(X_train, y_train)
val_ds   = CSVDataset(X_val,   y_val)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

print(train_dl.dataset.y.unique())

# 4) Model -------------------------------------------------------------------
in_features = X_train.shape[1]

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

model = MLP(in_features, num_classes).to(DEVICE)

if is_binary:
    criterion = nn.BCEWithLogitsLoss()
else:
    criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
best_val_acc = 0.0

# 5) Training loop -----------------------------------------------------------
def accuracy(outputs, targets):
    if is_binary:
        preds = (torch.sigmoid(outputs).view(-1) >= 0.5).long()
    else:
        preds = outputs.argmax(dim=1)
    return (preds == targets).float().mean().item()

for epoch in range(1, EPOCHS+1):
    model.train()
    train_loss, train_acc = 0.0, 0.0
    for xb, yb in train_dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        if is_binary:
            yb_f = yb.float().view(-1, 1)
            loss = criterion(logits, yb_f)
        else:
            loss = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
        train_acc  += accuracy(logits.detach(), yb) * xb.size(0)

    model.eval()
    val_loss, val_acc = 0.0, 0.0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            if is_binary:
                yb_f = yb.float().view(-1, 1)
                loss = criterion(logits, yb_f)
            else:
                loss = criterion(logits, yb)
            val_loss += loss.item() * xb.size(0)
            val_acc  += accuracy(logits, yb) * xb.size(0)

    ntr, nva = len(train_ds), len(val_ds)
    train_loss /= ntr; train_acc /= ntr
    val_loss   /= nva; val_acc   /= nva

    print(f"Epoch {epoch:02d} | "
          f"train_loss {train_loss:.4f} acc {train_acc:.3f} | "
          f"val_loss {val_loss:.4f} acc {val_acc:.3f}")

    # simple checkpoint
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "in_features": in_features,
            "num_classes": num_classes,
            "classes": list(y_index.astype(str)),
            "num_mask": num_mask,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "columns": list(X_cols),
        }, "best_model.pt")

print("Best val acc:", best_val_acc)

# def get_diagnosis():
#     mal = 0
#     ben = 0
#     for index, row in df.iterrows():
#         if row['diagnosis'] == 'M':
#             mal += 1
#         else:
#             ben += 1
#     print("Malignant: ", mal)
#     print("Benign: ", ben)


# def main():
#     get_diagnosis()




# if __name__ == "__main__":
#     main()