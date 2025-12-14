# ============================================
# Trainable-damping Energy-Energy Flow Network (EnFN / E2FN) in PyTorch Geometric with edge attention. Basically the same as EnFN, but with a different model.
# - Uses energyflow.qg_jets dataset
# - Edge-update-only network (no node updates)
# - tau and w are trainable but constrained to stay >0 (collinear-safe form)
# - Saves training curves and ROC curve as PNG
# - Includes numerical collinear-splitting test on 10 jets
# ============================================

from __future__ import print_function, division

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

# energyflow imports (dataset)
import energyflow as ef
from energyflow.datasets import qg_jets

from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# =========================
# 1. Settings
# =========================

train_samples, val_samples, test_samples = 75000, 10000, 15000

# Jet radius used for normalization of angles
R_JET = 0.4

# Edge feature dimension:
# [ yi/R, phii/R, yj/R, phij/R, dy/R, dphi/R, dR/R ]
EDGE_FEAT_DIM = 7
DTYPE = torch.float32
# Network sizes
PHI_HIDDEN = [128, 128]
PHI_LATENT_DIM = 256
F_HIDDEN = [128, 64]
NUM_CLASSES = 2

NUM_EPOCHS = 100          # keep same as EFN
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-5
MAX_GRAD_NORM = 5.0

PHI_LATENT = 256
ATTN_HIDDEN = 64

# Physics regularization strength for tau, w (can be small)
PHYS_LAMBDA = 1e-4  # set to 0 if you want no regularization

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


# =========================
# 2. Load and preprocess jets (same as EFN example)
# =========================

total = train_samples + val_samples + test_samples
X, y = qg_jets.load(total)

# Ignore PID: use [:,:,0:3] = [pT(or E), y, phi]
X = X[:, :, :3]
print("Loaded q/g jets: X shape =", X.shape, "labels shape =", y.shape)

# Preprocess exactly like EFN:
# - center jets in (y, phi) by pT-weighted average
# - normalize pT so that sum_i z_i = 1
for jet in X:
    mask = jet[:, 0] > 0
    if mask.sum() == 0:
        continue
    yphi_avg = np.average(jet[mask, 1:3], weights=jet[mask, 0], axis=0)
    jet[mask, 1:3] -= yphi_avg
    jet[mask, 0] /= jet[mask, 0].sum()

print("Finished preprocessing (centering + pT normalization)")

# Simple contiguous split
indices = np.arange(total)
train_idx = indices[:train_samples]
val_idx = indices[train_samples:train_samples + val_samples]
test_idx = indices[train_samples + val_samples:train_samples + val_samples + test_samples]


# =========================
# 3. Estimate a typical kT scale for tau initialization
# =========================

def estimate_kT_scale(X, indices, R=R_JET, max_jets=1000, max_pairs_per_jet=200):
    """Estimate a typical kT scale from a subset of jets."""
    kT_vals = []

    use_indices = indices[:min(len(indices), max_jets)]
    for j in use_indices:
        jet = X[j]
        mask = jet[:, 0] > 0
        z = jet[mask, 0]
        yphi = jet[mask, 1:3]
        n = z.shape[0]
        if n < 2:
            continue

        # all unordered pairs i<j
        idx_i, idx_j = np.triu_indices(n, k=1)
        if len(idx_i) == 0:
            continue

        # optionally subsample pairs to avoid huge sets
        if len(idx_i) > max_pairs_per_jet:
            sel = np.random.choice(len(idx_i), size=max_pairs_per_jet, replace=False)
            idx_i = idx_i[sel]
            idx_j = idx_j[sel]

        yi  = yphi[idx_i, 0]
        yj  = yphi[idx_j, 0]
        phii = yphi[idx_i, 1]
        phij = yphi[idx_j, 1]

        dy = yi - yj
        dphi = phii - phij
        dR = np.sqrt(dy**2 + dphi**2) + 1e-8

        zi = z[idx_i]
        zj = z[idx_j]

        kT = np.minimum(zi, zj) * dR
        kT_vals.append(kT)

    if not kT_vals:
        # fallback
        return 0.01

    kT_vals = np.concatenate(kT_vals)
    # Use median as a robust "typical" scale
    kT_med = np.median(kT_vals)
    return float(kT_med)


kT_med = estimate_kT_scale(X, train_idx, R=R_JET)
print(f"Estimated typical kT scale (median) = {kT_med:.5e}")
tau_init_value = max(kT_med, 1e-4)
print("Tau init:", tau_init_value)

TAU_TARGET = torch.tensor(tau_init_value, device=DEVICE, dtype=DTYPE)
W_TARGET   = torch.tensor(1.0, device=DEVICE, dtype=DTYPE)

# =========================
# 4. Build EnFN graphs: edges = particle pairs
# =========================

from torch.utils.data import Dataset


def pairwise_enfn_from_jet(jet, label, R=R_JET):
    """
    Construct a PyG Data object for a single jet.

    - Nodes: (implicit) particles, but we do NOT update them.
    - Edges: all unordered pairs (i,j), i<j.
    - data.x   : per-pair features [yi/R, phii/R, yj/R, phij/R, dy/R, dphi/R, dR/R]
    - data.zi  : e_i for each pair
    - data.zj  : e_j for each pair
    - data.dR  : deltaR_ij for each pair
    - data.y   : jet label (0 or 1)
    """

    mask = jet[:, 0] > 0
    z = jet[mask, 0]          # [n]
    yphi = jet[mask, 1:3]     # [n, 2]
    n = z.shape[0]

    # Handle degenerate jets
    if n < 2:
        x = torch.zeros((1, EDGE_FEAT_DIM), dtype=torch.float32)
        zi = torch.zeros((1, 1), dtype=torch.float32)
        zj = torch.zeros((1, 1), dtype=torch.float32)
        dR = torch.zeros((1, 1), dtype=torch.float32)
        data_y = torch.tensor(label, dtype=torch.long)
        return Data(x=x, zi=zi, zj=zj, dR=dR, y=data_y)

    # All unordered pairs i<j
    idx_i, idx_j = np.triu_indices(n, k=1)

    yi   = yphi[idx_i, 0]
    yj   = yphi[idx_j, 0]
    phii = yphi[idx_i, 1]
    phij = yphi[idx_j, 1]

    dy   = yi - yj
    dphi = phii - phij
    dR   = np.sqrt(dy**2 + dphi**2) + 1e-8

    zi = z[idx_i]
    zj = z[idx_j]

    # Edge features: richer than before in trial 1
    edge_feats = np.stack([
        yi / R,
        phii / R,
        yj / R,
        phij / R,
        dy / R,
        dphi / R,
        dR / R
    ], axis=1)  # [num_pairs, 7]

    x = torch.tensor(edge_feats, dtype=torch.float32)
    zi_t = torch.tensor(zi, dtype=torch.float32).view(-1, 1)
    zj_t = torch.tensor(zj, dtype=torch.float32).view(-1, 1)
    dR_t = torch.tensor(dR, dtype=torch.float32).view(-1, 1)
    data_y = torch.tensor(label, dtype=torch.long)

    return Data(x=x, zi=zi_t, zj=zj_t, dR=dR_t, y=data_y)


class QGJetsEnFNDataset(Dataset):
    """
    Torch Dataset producing EnFN graphs as PyG Data objects.
    """
    def __init__(self, X, y, indices, R=R_JET):
        self.X = X
        self.y = y
        self.indices = np.array(indices)
        self.R = R

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        j = self.indices[idx]
        jet = self.X[j]
        label = int(self.y[j])
        return pairwise_enfn_from_jet(jet, label, R=self.R)


train_dataset = QGJetsEnFNDataset(X, y, train_idx)
val_dataset   = QGJetsEnFNDataset(X, y, val_idx)
test_dataset  = QGJetsEnFNDataset(X, y, test_idx)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print("Built datasets:",
      len(train_dataset), "train,",
      len(val_dataset), "val,",
      len(test_dataset), "test jets")


# =========================
# 5. EnFN edge-update model with trainable tau and w
# =========================

def inv_softplus(x):
    """Inverse of softplus for positive x."""
    # softplus(a) = log(1 + exp(a)); invert via expm1
    return np.log(np.expm1(x))


class EnFNGNN(nn.Module):
    """
    Energy-Energy Flow Network as an edge-update-only network:

      - h_ij = phi(edge_features_ij)
      - kT_ij = min(e_i,e_j) * deltaR_ij
      - d_ij = damping(kT_ij; tau,w)
      - w_ij = e_i e_j d_ij
      - m_ij = w_ij * h_ij
      - g    = sum_{pairs in jet} m_ij
      - logits = F(g)

    tau and w are trainable but constrained via softplus to remain >0,
    ensuring d(kT->0) -> 0 and hence collinear safety.
    """
    def __init__(self, edge_in_dim, phi_hidden, phi_latent_dim,
                 F_hidden, tau_init, w_init=1.0, num_classes=2):
        super().__init__()

        # phi: edge MLP
        layers = []
        prev = edge_in_dim
        for h in phi_hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, phi_latent_dim))
        layers.append(nn.ReLU())
        self.phi = nn.Sequential(*layers)

        # F: jet-level MLP
        layers_F = []
        prev = phi_latent_dim
        for h in F_hidden:
            layers_F.append(nn.Linear(prev, h))
            layers_F.append(nn.ReLU())
            prev = h
        layers_F.append(nn.Linear(prev, num_classes))
        self.F = nn.Sequential(*layers_F)

        # Raw parameters for tau and w
        tau_raw_init = inv_softplus(tau_init)
        w_raw_init   = inv_softplus(w_init)

        self.tau_raw = nn.Parameter(torch.tensor(tau_raw_init, dtype=torch.float32))
        self.w_raw   = nn.Parameter(torch.tensor(w_raw_init,   dtype=torch.float32))

    def get_tau_w(self):
        # Constrain tau, w > 0 via softplus
        tau = F.softplus(self.tau_raw) + 1e-6
        w   = F.softplus(self.w_raw)   + 1e-6
        return tau, w

    def forward(self, data):
        # data.x  : [E_total, EDGE_FEAT_DIM]
        # data.zi : [E_total, 1]
        # data.zj : [E_total, 1]
        # data.dR : [E_total, 1]
        # data.batch: [E_total]

        x = data.x
        zi = data.zi
        zj = data.zj
        dR = data.dR

        # Edge embedding
        h = self.phi(x)  # [E_total, phi_latent_dim]

        # Damping with trainable tau, w (collinear-safe)
        tau, w = self.get_tau_w()

        kT = torch.minimum(zi, zj) * dR      # [E_total, 1]
        kT_over_tau = kT / tau
        kT_over_tau = torch.clamp(kT_over_tau, min=0.0)
        power = kT_over_tau.pow(1.0 / w)     # (kT/tau)^{1/w}
        d_damp = power / (power + 1.0)       # [E_total, 1]

        # Edge weights: e_i e_j d_ij
        w_ij = zi * zj * d_damp              # [E_total, 1]

        h_weighted = h * w_ij                # apply weights

        # Sum over pairs for each jet
        g = global_add_pool(h_weighted, data.batch)  # [B, phi_latent_dim]

        logits = self.F(g)                   # [B, num_classes]
        return logits


class EnFN_Attention(nn.Module):
    def __init__(self):
        super().__init__()

        self.phi = nn.Sequential(
            nn.Linear(EDGE_FEAT_DIM, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, PHI_LATENT), nn.ReLU()
        )

        self.attn = nn.Sequential(
            nn.Linear(PHI_LATENT, ATTN_HIDDEN),
            nn.ReLU(),
            nn.Linear(ATTN_HIDDEN, 1)
        )

        self.F = nn.Sequential(
            nn.Linear(PHI_LATENT, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )

        self.tau_raw = nn.Parameter(torch.tensor(inv_softplus(tau_init_value), dtype=DTYPE))
        self.w_raw   = nn.Parameter(torch.tensor(inv_softplus(1.0), dtype=DTYPE))

    def get_tau_w(self):
        return F.softplus(self.tau_raw)+1e-6, F.softplus(self.w_raw)+1e-6

    def forward(self, data):
        h = self.phi(data.x)
        alpha = torch.sigmoid(self.attn(h))

        tau, w = self.get_tau_w()
        inv_w = torch.reciprocal(w)

        kT = torch.minimum(data.zi, data.zj) * data.dR
        power = (kT / tau).pow(inv_w)
        damp = power / (power + 1.0)

        h = h * (alpha * data.zi * data.zj * damp)
        g = global_add_pool(h, data.batch)

        return self.F(g)




model = EnFN_Attention().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)
criterion = nn.CrossEntropyLoss()

# Print parameter counts
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(model)


# =========================
# 6. Train & eval helpers
# =========================

def physics_regularization(model):
    """Weak regularization to keep tau,w near reference values."""
    tau, w = model.get_tau_w()
    loss_tau = (torch.log(tau / TAU_TARGET)) ** 2
    loss_w   = (torch.log(w   / W_TARGET)) ** 2
    return PHYS_LAMBDA * (loss_tau + loss_w)


def run_epoch(loader, model, optimizer=None):
    if optimizer is None:
        model.eval()
    else:
        model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        batch = batch.to(DEVICE)
        logits = model(batch)
        data_loss = criterion(logits, batch.y)

        if optimizer is not None:
            phys_loss = physics_regularization(model)
            loss = data_loss + phys_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
        else:
            loss = data_loss

        total_loss += float(loss.item()) * batch.y.size(0)
        preds = logits.argmax(dim=1)
        total_correct += int((preds == batch.y).sum().item())
        total_samples += batch.y.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def get_predictions(loader, model):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch)
            probs = F.softmax(logits, dim=1)[:, 1]  # probability of class 1 (quark)
            all_scores.append(probs.cpu().numpy())
            all_labels.append(batch.y.cpu().numpy())
    all_scores = np.concatenate(all_scores, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_labels, all_scores


# =========================
# 7. Training loop (5 epochs, like EFN) + history logging
# =========================

best_val_auc = 0.0
best_state = None

train_loss_hist = []
val_loss_hist   = []
train_acc_hist  = []
val_acc_hist    = []
val_auc_hist    = []
tau_hist        = []
w_hist          = []

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss, train_acc = run_epoch(train_loader, model, optimizer)
    val_loss, val_acc = run_epoch(val_loader, model, optimizer=None)

    val_labels, val_scores = get_predictions(val_loader, model)
    val_auc = roc_auc_score(val_labels, val_scores)

    tau_val, w_val = model.get_tau_w()

    print(f"Epoch {epoch:02d} | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
          f"Val AUC: {val_auc:.4f} | "
          f"tau={tau_val.item():.5e} | w={w_val.item():.5f}")

    # Save history
    train_loss_hist.append(train_loss)
    val_loss_hist.append(val_loss)
    train_acc_hist.append(train_acc)
    val_acc_hist.append(val_acc)
    val_auc_hist.append(val_auc)
    tau_hist.append(tau_val.item())
    w_hist.append(w_val.item())

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}

# Load best (by val AUC) before final test
if best_state is not None:
    model.load_state_dict(best_state)
    model.to(DEVICE)

# =========================
# 8. Test performance and ROC
# =========================

test_labels, test_scores = get_predictions(test_loader, model)
test_auc = roc_auc_score(test_labels, test_scores)
fpr, tpr, thresholds = roc_curve(test_labels, test_scores)

print()
print("Trainable-damping EnFN (PyG) Test AUC:", test_auc)
tau_final, w_final = model.get_tau_w()
print(f"Final learned tau={tau_final.item():.5e}, w={w_final.item():.5f}")
print()

# ---- Save ROC curve plot ----
plt.figure(figsize=(5, 4))
plt.plot(tpr, 1 - fpr, label=f"EnFN (AUC = {test_auc:.4f})", color="black")
plt.xlabel("Quark Jet Efficiency")
plt.ylabel("Gluon Jet Rejection")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend(loc="lower left", frameon=False)
plt.title("Energy-Energy Flow Network (PyG) ROC")
plt.tight_layout()
plt.savefig("enfn_roc_curve_att.png", dpi=300)
plt.show()

# ---- Save training curves plot ----
epochs = np.arange(1, NUM_EPOCHS + 1)

plt.figure(figsize=(12, 8))

# Loss
plt.subplot(2, 2, 1)
plt.plot(epochs, train_loss_hist, label="Train Loss")
plt.plot(epochs, val_loss_hist, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Training & Validation Loss")

# Accuracy
plt.subplot(2, 2, 2)
plt.plot(epochs, train_acc_hist, label="Train Acc")
plt.plot(epochs, val_acc_hist, label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Training & Validation Accuracy")

# AUC
plt.subplot(2, 2, 3)
plt.plot(epochs, val_auc_hist, label="Val AUC")
plt.xlabel("Epoch")
plt.ylabel("AUC")
plt.legend()
plt.title("Validation AUC")

# Tau and w
plt.subplot(2, 2, 4)
plt.plot(epochs, tau_hist, label="Tau")
plt.plot(epochs, w_hist, label="w")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend()
plt.title("Learned Damping Parameters")

plt.tight_layout()
plt.savefig("enfn_training_curves_att.png", dpi=300)
plt.show()

# ---- Save raw histories (optional but useful) ----
np.savez(
    "enfn_training_history_att.npz",
    train_loss=np.array(train_loss_hist),
    val_loss=np.array(val_loss_hist),
    train_acc=np.array(train_acc_hist),
    val_acc=np.array(val_acc_hist),
    val_auc=np.array(val_auc_hist),
    tau=np.array(tau_hist),
    w=np.array(w_hist),
)

np.savez(
    "enfn_test_results_att.npz",
    test_labels=test_labels,
    test_scores=test_scores,
    fpr=fpr,
    tpr=tpr,
)


# =========================
# 9. Numerical collinear-splitting test (10 cases)
# =========================

def make_collinear_split_jet(jet):
    """
    Given a preprocessed jet [max_particles, 3],
    perform a collinear split on one particle:
      (e, y, phi) -> (e/2, y, phi) + (e/2, y, phi)
    using an empty slot (zero-padded entry) for the new particle.
    """
    jet_split = jet.copy()
    mask = jet_split[:, 0] > 0
    nonzero_indices = np.where(mask)[0]
    zero_indices = np.where(~mask)[0]

    if len(nonzero_indices) == 0 or len(zero_indices) == 0:
        # Can't split cleanly; return original
        return jet_split

    # Choose a particle to split (here just take the first non-zero)
    idx = nonzero_indices[0]
    new_idx = zero_indices[0]

    e = jet_split[idx, 0]
    y_ = jet_split[idx, 1]
    phi_ = jet_split[idx, 2]

    # Split energy equally between two collinear daughters
    jet_split[idx, 0] = e / 2.0
    jet_split[new_idx, 0] = e / 2.0
    jet_split[new_idx, 1] = y_
    jet_split[new_idx, 2] = phi_

    # Sum of energies remains the same; y,phi center unchanged because both at same location
    return jet_split


def jet_to_data(jet):
    # Label is irrelevant for this test; we use 0 as a dummy.
    return pairwise_enfn_from_jet(jet, label=0, R=R_JET)


def collinear_splitting_test(model, X, indices, num_cases=10):
    """
    For num_cases jets:
      - compute model score before split
      - perform collinear split on one particle
      - compute score after split
      - print the absolute difference
    """
    model.eval()
    chosen = np.random.choice(indices, size=num_cases, replace=False)

    print("\nCollinear-splitting test (10 jets):")
    with torch.no_grad():
        for i, j_idx in enumerate(chosen):
            jet = X[j_idx]  # preprocessed jet
            jet_split = make_collinear_split_jet(jet)

            data_unsplit = jet_to_data(jet)
            data_split   = jet_to_data(jet_split)

            batch = Batch.from_data_list([data_unsplit, data_split]).to(DEVICE)
            logits = model(batch)
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()

            diff = abs(probs[0] - probs[1])

            print(f"Case {i+1:02d} | jet idx={j_idx} | "
                  f"score_unsplit={probs[0]:.6f} | score_split={probs[1]:.6f} | "
                  f"diff={diff:.3e}")


# Run the collinear test on 10 jets from the test set
collinear_splitting_test(model, X, test_idx, num_cases=10)
