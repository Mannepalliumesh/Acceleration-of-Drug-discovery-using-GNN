# gnn_tox21.py  — improved/tunable GNN for Tox21
import argparse, os
from typing import Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool, global_add_pool, global_max_pool
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

# -----------------------------
# Args
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default="./data")
parser.add_argument("--dataset", type=str, default="Tox21")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-5)
parser.add_argument("--hidden_dim", type=int, default=128)
parser.add_argument("--num_layers", type=int, default=3)
parser.add_argument("--dropout", type=float, default=0.2)
parser.add_argument("--pooling", type=str, choices=["mean", "add", "max"], default="mean")
parser.add_argument("--use_scheduler", action="store_true")
parser.add_argument("--pos_weight", action="store_true", help="use class-imbalance weighting")
parser.add_argument("--early_stop_patience", type=int, default=15)
parser.add_argument("--grad_clip", type=float, default=0.0)
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--debug_shapes", action="store_true")
args = parser.parse_args()

# -----------------------------
# Repro
# -----------------------------
def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
set_seed(42)

# -----------------------------
# Data
# -----------------------------
print("Loading dataset:", args.dataset)
dataset = MoleculeNet(root=args.root, name=args.dataset)

# Detect number of tasks (handles [12] or [1,12])
sample = dataset[0]
if sample.y is None:
    raise ValueError("Dataset has no labels!")
if sample.y.dim() == 1:
    num_tasks = sample.y.size(0)
elif sample.y.dim() == 2:
    num_tasks = sample.y.size(1)
else:
    raise ValueError(f"Unexpected label shape: {sample.y.shape}")
print("Number of tasks:", num_tasks)

torch.manual_seed(42)
perm = torch.randperm(len(dataset))
n = len(dataset)
train_idx = perm[:int(0.8*n)]
val_idx   = perm[int(0.8*n):int(0.9*n)]
test_idx  = perm[int(0.9*n):]

train_dataset = dataset[train_idx]
val_dataset   = dataset[val_idx]
test_dataset  = dataset[test_idx]

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

# -----------------------------
# Utils
# -----------------------------
def compute_pos_weight(ds, num_tasks: int) -> torch.Tensor:
    """
    pos_weight for BCEWithLogitsLoss = N_neg / N_pos (per task).
    Ignores NaNs in labels.
    """
    Ys = []
    for d in ds:
        y = d.y
        if y is None: continue
        if y.dim() == 2:  # [1,T]
            y = y.squeeze(0)
        Ys.append(y.unsqueeze(0))
    Y = torch.vstack(Ys)  # [N,T] with NaNs
    mask = ~torch.isnan(Y)
    pos = (Y == 1) & mask
    neg = (Y == 0) & mask
    pos_count = pos.sum(dim=0).float()
    neg_count = neg.sum(dim=0).float()
    pw = neg_count / (pos_count + 1e-8)
    pw[~torch.isfinite(pw)] = 1.0
    return pw

def compute_metrics(y_true, y_pred_logits, mask):
    y_prob = 1/(1+np.exp(-y_pred_logits))
    T = y_true.shape[1]
    per_task_auc, per_task_acc, per_task_prec, per_task_rec, per_task_f1 = [], [], [], [], []
    for t in range(T):
        valid = mask[:, t].astype(bool)
        if valid.sum() < 5:
            per_task_auc.append(np.nan); per_task_acc.append(np.nan)
            per_task_prec.append(np.nan); per_task_rec.append(np.nan); per_task_f1.append(np.nan)
            continue
        yt = y_true[valid, t]
        yp = y_prob[valid, t]
        yp_bin = (yp >= 0.5).astype(int)
        try:
            auc = roc_auc_score(yt, yp)
        except ValueError:
            auc = np.nan
        per_task_auc.append(auc)
        per_task_acc.append(accuracy_score(yt, yp_bin))
        per_task_prec.append(precision_score(yt, yp_bin, zero_division=0))
        per_task_rec.append(recall_score(yt, yp_bin, zero_division=0))
        per_task_f1.append(f1_score(yt, yp_bin, zero_division=0))
    def macro(arr):
        arr2 = np.array(arr); valid = ~np.isnan(arr2)
        return float(np.nan) if valid.sum()==0 else float(arr2[valid].mean())
    return {
        "per_task_auc": np.array(per_task_auc),
        "per_task_acc": np.array(per_task_acc),
        "per_task_prec": np.array(per_task_prec),
        "per_task_rec": np.array(per_task_rec),
        "per_task_f1": np.array(per_task_f1),
        "macro_auc": macro(per_task_auc),
        "macro_acc": macro(per_task_acc),
        "macro_f1": macro(per_task_f1)
    }

# -----------------------------
# Model
# -----------------------------
class GINEncoder(nn.Module):
    def __init__(self, in_channels, hidden_dim, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            in_c = in_channels if i == 0 else hidden_dim
            nn_lin = nn.Sequential(
                nn.Linear(in_c, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINConv(nn_lin))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.num_layers = num_layers

    def forward(self, x, edge_index, batch):
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
        return x  # node embeddings

class GNNModel(nn.Module):
    def __init__(self, in_channels, hidden_dim, num_layers, num_tasks, pooling="mean", dropout=0.2):
        super().__init__()
        self.encoder = GINEncoder(in_channels, hidden_dim, num_layers=num_layers)
        self.pooling = pooling
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, num_tasks)
        )

    def pool(self, x, batch):
        if self.pooling == "add":
            return global_add_pool(x, batch)
        elif self.pooling == "max":
            return global_max_pool(x, batch)
        else:
            return global_mean_pool(x, batch)

    def forward(self, data):
        x = data.x
        if x is None:
            if hasattr(data, "atomic_numbers"):
                x = data.atomic_numbers.view(-1,1).float()
            else:
                x = torch.ones((data.num_nodes,1), device=data.edge_index.device)
        h_nodes = self.encoder(x, data.edge_index, data.batch)
        h_graph = self.pool(h_nodes, data.batch)
        return self.head(h_graph)  # [B, T]

# Instantiate
in_channels = dataset.num_node_features
if in_channels == 0:
    print("Warning: dataset has 0 node features; using scalar ones.")
model = GNNModel(
    in_channels if in_channels>0 else 1,
    args.hidden_dim, args.num_layers, num_tasks,
    pooling=args.pooling, dropout=args.dropout
).to(args.device)

# Loss
if args.pos_weight:
    pw = compute_pos_weight(train_dataset, num_tasks).to(args.device)
    print("Using pos_weight:", pw.cpu().numpy())
    criterion = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pw)
else:
    criterion = nn.BCEWithLogitsLoss(reduction='none')

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5) if args.use_scheduler else None

# -----------------------------
# Train / Eval
# -----------------------------
def train_epoch(model, loader, optimizer, device, debug_shapes=False):
    model.train()
    total_loss = 0.0
    first = True
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch)
        y = batch.y
        if y.dim() == 3 and y.size(1) == 1:  # [B,1,T] -> [B,T]
            y = y.squeeze(1)
        mask = ~torch.isnan(y)
        loss_mat = criterion(logits, torch.nan_to_num(y, nan=0.0))
        loss = (loss_mat * mask.float()).sum() / (mask.float().sum() + 1e-8)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        total_loss += float(loss.item()) * batch.num_graphs
        if debug_shapes and first:
            print(f"[DEBUG] logits: {tuple(logits.shape)}, y: {tuple(y.shape)}")
            first = False
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, preds, masks = [], [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y
        if y.dim() == 3 and y.size(1) == 1:
            y = y.squeeze(1)
        y_np = y.cpu().numpy()
        mask = ~np.isnan(y_np)
        ys.append(y_np)
        preds.append(logits.cpu().numpy())
        masks.append(mask)
    ys = np.vstack(ys)
    preds = np.vstack(preds)
    masks = np.vstack(masks)
    metrics = compute_metrics(ys, preds, masks)
    return metrics, ys, preds, masks

# -----------------------------
# Main loop (with early stopping)
# -----------------------------
best_val = -1.0
best_state = None
epochs_no_improve = 0

for epoch in range(1, args.epochs+1):
    loss = train_epoch(model, train_loader, optimizer, args.device, debug_shapes=args.debug_shapes)
    val_metrics, _, _, _ = evaluate(model, val_loader, args.device)
    val_auc = val_metrics["macro_auc"]
    print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val Macro AUC: {val_auc:.4f}")
    if scheduler is not None and np.isfinite(val_auc):
        scheduler.step(val_auc)
    # early stopping
    improved = np.isfinite(val_auc) and (val_auc > best_val + 1e-6)
    if improved:
        best_val = val_auc
        best_state = model.state_dict()
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}. Best Val AUC: {best_val:.4f}")
            break

if best_state is not None:
    model.load_state_dict(best_state)

test_metrics, y_test, preds_test, masks_test = evaluate(model, test_loader, args.device)
print("=== TEST METRICS ===")
print(f"Macro AUC: {test_metrics['macro_auc']:.4f}")
print(f"Macro Accuracy: {test_metrics['macro_acc']:.4f}")
print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
print("Per-task AUCs:", test_metrics["per_task_auc"])

# Save predictions + true labels for plotting
probs = 1/(1+np.exp(-preds_test))
df_pred = pd.DataFrame(probs, columns=[f"task_{i}" for i in range(probs.shape[1])])
df_true = pd.DataFrame(y_test, columns=[f"true_task_{i}" for i in range(y_test.shape[1])])
df_out = pd.concat([df_pred, df_true], axis=1)
df_out.to_csv("test_predictions_probs.csv", index=False)
print("Saved test_predictions_probs.csv (preds + true labels). Done.")
torch.save(model.state_dict(), "gnn_tox21_best_model.pth")
print("Saved trained model to gnn_tox21_best_model.pth")