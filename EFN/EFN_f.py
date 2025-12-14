#  ______ ______ _   _
# |  ____|  ____| \ | |
# | |__  | |__  |  \| |
# |  __| |  __| | . ` |
# | |____| |    | |\  |
# |______|_|    |_| \_|
#  ________   __          __  __ _____  _      ______
# |  ____\ \ / /    /\   |  \/  |  __ \| |    |  ____|
# | |__   \ V /    /  \  | \  / | |__) | |    | |__
# |  __|   > <    / /\ \ | |\/| |  ___/| |    |  __|
# | |____ / . \  / ____ \| |  | | |    | |____| |____
# |______/_/ \_\/_/    \_\_|  |_|_|    |______|______|

# EnergyFlow - Python package for high-energy particle physics.
# Copyright (C) 2017-2020 Patrick T. Komiske III and Eric Metodiev

from __future__ import absolute_import, division, print_function

import numpy as np

import energyflow as ef
from energyflow.archs.efn import EFN
from energyflow.datasets import qg_jets
from energyflow.utils import data_split, to_categorical

from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

################################### SETTINGS ##################################
###############################################################################

# data controls, can go up to 2000000 total for full dataset
train, val, test = 75000, 10000, 15000

# network architecture parameters
Phi_sizes, F_sizes = (100, 100, 128), (100, 100, 100)

# network training parameters
num_epoch = 100
batch_size = 500

###############################################################################

# load data
X, y = qg_jets.load(train + val + test)

# ignore pid information
X = X[:, :, :3]

# convert labels to categorical
Y = to_categorical(y, num_classes=2)

print('Loaded quark and gluon jets')

# preprocess by centering jets and normalizing pts
for x in X:
    mask = x[:, 0] > 0
    yphi_avg = np.average(x[mask, 1:3], weights=x[mask, 0], axis=0)
    x[mask, 1:3] -= yphi_avg
    x[mask, 0] /= x[:, 0].sum()

print('Finished preprocessing')

# do train/val/test split
(z_train, z_val, z_test,
 p_train, p_val, p_test,
 Y_train, Y_val, Y_test) = data_split(X[:, :, 0], X[:, :, 1:], Y,
                                      val=val, test=test)

print('Done train/val/test split')
print('Model summary:')

# build architecture
#efn = EFN(input_dim=2, Phi_sizes=Phi_sizes, F_sizes=F_sizes)
#There are default options for adding dropout layers in EFN
efn = EFN(
    input_dim=2,
    Phi_sizes=Phi_sizes,
    F_sizes=F_sizes,
    F_dropouts=0.3,
    latent_dropout=0.1,
    Phi_l2_regs=1e-4,
    F_l2_regs=1e-4
)


# train model ------------- (CAPTURE HISTORY) -----------------
history = efn.fit([z_train, p_train], Y_train,
                  epochs=num_epoch,
                  batch_size=batch_size,
                  validation_data=([z_val, p_val], Y_val),
                  verbose=1)

# =========================
# Save training & validation loss curves
# =========================

train_loss = history.history['loss']
val_loss   = history.history['val_loss']
epochs = np.arange(1, num_epoch + 1)

plt.figure(figsize=(6, 4))
plt.plot(epochs, train_loss, label='Train Loss')
plt.plot(epochs, val_loss, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('EFN Training & Validation Loss')
plt.legend()
plt.tight_layout()
plt.savefig('efn_training_val_loss.png', dpi=300)
plt.show()

# (Optional) If you want to also save accuracy curves and Keras was tracking 'acc'/'val_acc':
if 'acc' in history.history:
    train_acc = history.history['acc']
    val_acc   = history.history['val_acc']

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_acc, label='Train Acc')
    plt.plot(epochs, val_acc, label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('EFN Training & Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('efn_training_val_accuracy.png', dpi=300)
    plt.show()

# =========================
# Test predictions and ROC
# =========================

# get predictions on test data
preds = efn.predict([z_test, p_test], batch_size=1000)

# get ROC curve
efn_fp, efn_tp, threshs = roc_curve(Y_test[:, 1], preds[:, 1])

# get area under the ROC curve
auc = roc_auc_score(Y_test[:, 1], preds[:, 1])
print()
print('EFN AUC:', auc)
print()

# --------- Save a clean ROC-only figure ----------
plt.figure(figsize=(5, 4))
plt.plot(efn_tp, 1 - efn_fp, '-', color='black', label=f'EFN (AUC = {auc:.4f})')
plt.xlabel('Quark Jet Efficiency')
plt.ylabel('Gluon Jet Rejection')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend(loc='lower left', frameon=False)
plt.title('EFN ROC Curve')
plt.tight_layout()
plt.savefig('efn_roc_curve.png', dpi=300)
plt.show()

# =========================
# Original EFN comparison + filter plot (saved as well)
# =========================

plt.rcParams['font.family'] = 'serif'
plt.rcParams['figure.autolayout'] = True

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

######################### ROC Curve Plot #########################

# get multiplicity and mass for comparison
masses = np.asarray([ef.ms_from_p4s(ef.p4s_from_ptyphims(x).sum(axis=0)) for x in X])
mults  = np.asarray([np.count_nonzero(x[:, 0]) for x in X])
mass_fp, mass_tp, _ = roc_curve(Y[:, 1], -masses)
mult_fp, mult_tp, _ = roc_curve(Y[:, 1], -mults)

# plot the ROC curves
axes[0].plot(efn_tp, 1 - efn_fp, '-', color='black', label='EFN')
axes[0].plot(mass_tp, 1 - mass_fp, '-', color='blue', label='Jet Mass')
axes[0].plot(mult_tp, 1 - mult_fp, '-', color='red', label='Multiplicity')

# axes labels
axes[0].set_xlabel('Quark Jet Efficiency')
axes[0].set_ylabel('Gluon Jet Rejection')

# axes limits
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1)

# make legend
axes[0].legend(loc='lower left', frameon=False)

######################### Filter Plot #########################

R, n = 0.4, 100
colors = ['Reds', 'Oranges', 'Greens', 'Blues', 'Purples', 'Greys']
grads = np.linspace(0.45, 0.55, 4)

# evaluate filters
Xf, Yf, Z = efn.eval_filters(R, n=n)

# plot filters
for i, z in enumerate(Z):
    axes[1].contourf(Xf, Yf, z / np.max(z), grads, cmap=colors[i % len(colors)])

axes[1].set_xticks(np.linspace(-R, R, 5))
axes[1].set_yticks(np.linspace(-R, R, 5))
axes[1].set_xticklabels(['-R', '-R/2', '0', 'R/2', 'R'])
axes[1].set_yticklabels(['-R', '-R/2', '0', 'R/2', 'R'])
axes[1].set_xlabel('Translated Rapidity y')
axes[1].set_ylabel('Translated Azimuthal Angle phi')
axes[1].set_title('Energy Flow Network Latent Space', fontdict={'fontsize': 10})

# save the combined figure (ROC + filters)
fig.savefig('efn_roc_and_filters.png', dpi=300)
plt.show()
