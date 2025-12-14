# Energy Flow Network (EFN) and Energy–Energy Flow Network (EnFN)

This repository contains implementations and experiments for Energy Flow Networks (EFN)
and Energy–Energy Flow Networks (EnFN), based on message-passing network interpretations.

---

## Files Overview

### 1. EFN.py
Baseline implementation of the Energy Flow Network (EFN) using the official
`energyflow` package.  
This code reproduces quark–gluon jet classification results.

Key features:
- Uses EnergyFlow's built-in EFN architecture.
- Standard preprocessing (jet centering and energy normalization)
- ROC curve evaluation and AUC reporting.

---

### 2. EnFN.py
PyTorch Geometric implementation of the Energy–Energy Flow Network (EnFN)
without attention.

Key features:
- Interprets EnFN as an "edge-update-only message passing network".
- Pairwise particle interactions encoded as graph edges.
- Collinear safety enforced via explicit energy–energy damping factors as in the EnFN paper.
- Trainable damping parameters.
- Training curves, ROC curve, and numerical collinear-splitting tests included.

---

### 3. EnFN_attention.py
Extended EnFN model with "edge attention", keeping the architecture otherwise
identical to the non-attention EnFN.

Key features:
- Attention applied multiplicatively to edge messages. There may be other ways however.
- No particle/node feature updates (edge-only MPN).
- Collinear safety preserved by construction.
- Exact experimental parity with EnFN.py:
  - Same preprocessing
  - Same training loop
  - Same evaluation metrics
  - Same collinear-splitting test

---

## Outputs

All the three architectures along with their outputs are saved in separate folders.

---

