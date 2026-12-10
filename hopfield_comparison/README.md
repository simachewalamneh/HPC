# hopfield_comparison

Three Hopfield models implemented in NumPy and compared under one protocol, on synthetic patterns and on image data:

| Year | Model | Role here | Module |
|---|---|---|---|
| 1982 | Two-state neurons, Hebbian storage, asynchronous updates | classical | `classical.py` |
| 1984 | Graded-response neurons, continuous dynamics `C du/dt = T V - u/R` | classical, realistic | `graded.py` |
| 2016 | Dense associative memory, energy `E = -sum_mu F(xi_mu . s)` | modern | `dense.py`, `dam_classifier.py` |

This folder is self-contained and leaves `numpy_predictive_coding/` untouched. Text output only; no plots.

## Models

- **1982:** `T_ij = (1/N) sum_mu xi_i xi_j`, `T_ii = 0`; `s_i <- sign(sum_j T_ij s_j)`; `E = -1/2 s.T.s`. An optional `center=True` (covariance rule) is an extension, not part of the paper.
- **1984:** `V_i = tanh(gain * u_i)`, RK4 integration of Eq. 5 until `max |du/dt| < tol`. The energy uses `-I.V` (the printed Eq. 7 has `+I.V`, which contradicts Eq. 8).
- **2016, pattern storage:** `E(s) = -sum_mu F(xi_mu . s)` with `F(x) = x^n` (`poly`) or `max(x,0)^n` (`rectified`). Update: `s_i <- sign(sum_mu [F(xi_i + sum_{j!=i} xi_j s_j) - F(-xi_i + sum_{j!=i} xi_j s_j)])`, i.e. the sign that gives the lower energy, so the energy never increases. `n = 2` is the 1982 network (tested to rounding error).
- **2016, trained classifier:** K memory units with weights over pixels and over label neurons; label response = energy drop when the label neuron switches to +1 with the other labels at -1; softmax cross-entropy; Adam; hand-written gradients checked against finite differences.

The 2016 equations are written from the published description, not copied from the paper. Check them against Krotov and Hopfield (2016) before quoting results.

## Layout

```
hopfield_comparison/
  src/hfcompare/    classical.py graded.py dense.py dam_classifier.py retrievers.py
                    patterns.py data.py baselines.py optim.py
  experiments/      exp1 ... exp6, common.py
  tests/            equivalence, energy descent, gradients, data
  run_all.sh        runs everything, writes results/*.txt
```

## Install and run

```bash
cd hopfield_comparison
pip install -e ".[dev,digits]"      # digits needs scikit-learn (bundled 8x8 digits, offline)
pytest
./run_all.sh digits quick           # about a few minutes
./run_all.sh mnist                  # needs data/mnist.npz or internet; slow
```

MNIST is read from `--mnist-path`, `data/mnist.npz`, or the cache used by `numpy_predictive_coding` (`<tmp>/mnist_pc_simple/mnist.npz`), otherwise downloaded from the Keras URL. All random generators are seeded.

## Experiments, hypotheses and preliminary results

All numbers below come from quick runs (15 trials per cell for synthetic experiments, 60 test images for exp5, 2 seeds for exp6) and are preliminary. Standard errors are large (up to about 0.13 for 15 trials). Rerun with the default settings before drawing conclusions. MNIST has not been run yet.

### Exp 3: exact relations (synthetic)
Dense `n = 2` equals 1982: the dense field equals `(4/N)` times the Hebbian field, and `E_dense = (2 N E_1982 - P N)/N^2`; both hold to about 1e-17. Energy never increases along 1982, 1984 and 2016 runs. Of 45 strictly stable 1982 fixed points (N = 60, P = 4), the number retained as minima of the 1984 model rises with gain: 8/45 at gain 2, 22/45 at 10, 32/45 at 50, 45/45 at 200 (none at gain 0.5 and 1).

### Exp 1: capacity (synthetic, N = 100, 10% cue noise, success = overlap >= 0.99)
Hypothesis: 1982 and 1984 fail beyond about 0.14 N patterns; dense networks store far more.
Capacity P* (largest P with success >= 0.9, grid 5 to 400): 1982: 5, 1984 (gain 20): 10, 2016 n=2: 5, n=3: 200, n=4: 400, n=6: 400 (the largest P tested, so those two are lower bounds). 1982 and 2016 n=2 give identical rates in every cell, as the equivalence requires. Matches the hypothesis.

### Exp 2: cue noise (synthetic)
At P = 10 all models recall up to 20% flips; at 30% flips 1982 drops to 0.40 while n = 3, 4, 6 stay at 1.00. At P = 40 (above classical capacity) 1982, 1984 and n = 2 never succeed, while n >= 3 succeed up to 30% flips (all n = 3, 4, 6 fall at 40%).

### Exp 4: correlated patterns (synthetic, N = 100, P = 10)
Hypothesis: correlation hurts 1982 and the dense network tolerates more of it. Success rates as the mean pairwise overlap grows from 0 to 0.66:

| mean overlap | 1982 | 1982+centered | 1984 | 2016 n=3 | 2016 n=6 |
|---|---|---|---|---|---|
| -0.01 | 1.00 | 0.47 | 0.93 | 1.00 | 1.00 |
| 0.04 | 0.80 | 0.27 | 0.93 | 1.00 | 1.00 |
| 0.17 | 0.20 | 0.00 | 0.00 | 1.00 | 1.00 |
| 0.36 | 0.00 | 0.00 | 0.00 | 0.13 | 1.00 |
| 0.66 | 0.00 | 0.00 | 0.00 | 0.00 | 0.13 |

Correlation degrades every model, and higher n shifts the failure point to higher correlation. Real images have mean overlap well above 0.36 (0.74 for MNIST digit prototypes in our earlier test).

### Exp 5: associative memory on digit images (8x8 digits, N = 64, preliminary)
Store m images, cue with a test image, label of the stored image closest to the final state. Accuracy at m = 200 (60 test images, s.e. about 0.04 to 0.06), reference "nearest stored (no dynamics)" in the first row:

| model | clean | 10% flips | 20% flips | bottom half erased |
|---|---|---|---|---|
| nearest stored (no dynamics) | 0.917 | 0.883 | 0.633 | 0.417 |
| 1982 | 0.100 | 0.100 | 0.100 | 0.100 |
| 1982+centered | 0.233 | 0.250 | 0.250 | 0.183 |
| 1984 (gain 10) | 0.100 | 0.100 | 0.100 | 0.100 |
| 1984+centered | 0.250 | 0.250 | 0.283 | 0.083 |
| 2016 n=2 | 0.100 | 0.100 | 0.100 | 0.100 |
| 2016 n=4 | 0.100 | 0.117 | 0.083 | 0.117 |
| 2016 n=8 | 0.383 | 0.350 | 0.317 | 0.300 |
| 2016 n=16 | 0.883 | 0.767 | 0.550 | 0.333 |
| 2016 n=32 | 0.883 | 0.883 | 0.650 | 0.400 |

Accuracy 0.100 is chance level for 10 classes; it is consistent with every cue ending in one common state, but this was not checked. Hypothesis supported: accuracy rises with n and reaches the nearest-stored reference at n >= 16, while 1982, 1984 and low-n dense networks fail on correlated images. The dense network at large n behaves like nearest-pattern retrieval and does not exceed it; none of the models handles erasure better than the reference.

### Exp 6: trained dense classifier (8x8 digits, K = 50, 10 epochs, 2 seeds, preliminary)
Reference: nearest centroid 0.898, softmax regression 0.956. Dense classifier test accuracy: n=1 0.970, n=2 0.966, n=3 0.964, n=5 0.933. Differences between n = 1, 2, 3 are within seed noise of a 540-image test set (about 0.008); n = 5 was worse with this training budget and a single learning rate (not tuned). Whether the order n helps on MNIST is open.

## Limitations

- Binarized pixels and a fully connected network ignore image geometry.
- Dense pattern storage at large n acts like nearest-pattern lookup; its cost grows with the number of stored patterns.
- The trained classifier is a different object from the storage memory (exp 5); both share the energy `F(xi . s)`.
- Hyperparameters for exp 6 were checked on the 8x8 digits only.
- MNIST results are not yet available.
