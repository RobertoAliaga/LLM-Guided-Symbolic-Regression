import numpy as np
import pandas as pd
import os

from data_generation import generate_data
from config import VALIDATION_DIR

# ============================================================
# Validation initial conditions
# ============================================================

np.random.seed(2001)

lower_bound = np.array([1, 3, 0, 0.5])
upper_bound = np.array([5, 8, 2, 3])

n_inside = 30
n_border = 30
n_outside = 30
n_outside50 = 30

width = upper_bound - lower_bound

# ============================================================
# Inside domain
# ============================================================

def sample_inside(n):

    return np.random.uniform(lower_bound, upper_bound, size=(n, len(lower_bound)))


# ============================================================
# Near boundaries
# One variable is forced close to a boundary
# ============================================================

def sample_border(n, border_frac=0.05):

    X = np.random.uniform(lower_bound, upper_bound, size=(n, len(lower_bound)))

    for i in range(n):

        j = np.random.randint(len(lower_bound))

        if np.random.rand() < 0.5:

            X[i, j] = np.random.uniform(lower_bound[j], lower_bound[j] + border_frac * width[j])

        else:

            X[i, j] = np.random.uniform(upper_bound[j] - border_frac * width[j], upper_bound[j])

    return X

# ============================================================
# Moderate extrapolation
# 1–2 variables above training domain
# Never negative
# ============================================================

def sample_outside(n, outside_frac=0.20):

    X = np.zeros((n, len(lower_bound)))

    for i in range(n):

        x = np.random.uniform(lower_bound, upper_bound)

        n_vars_out = np.random.randint(1, 4)

        idx_out = np.random.choice(len(lower_bound), size=n_vars_out, replace=False)

        for j in idx_out:

            x[j] = np.random.uniform(upper_bound[j], upper_bound[j] + outside_frac * width[j])

        X[i] = x

    return X

# ============================================================
# Generate ICs
# ============================================================

X_inside = sample_inside(n_inside)
X_border = sample_border(n_border)
X_outside = sample_outside(n_outside)
X_outside50 = sample_outside(n_outside50,outside_frac=0.50)

assert np.all(X_inside >= 0)
assert np.all(X_border >= 0)
assert np.all(X_outside >= 0)
assert np.all(X_outside50 >= 0)

# ============================================================
# Convert to generate_data() format
# ============================================================

inside_ics = {f"val_ic_{i+1}": X_inside[i] for i in range(n_inside)}

border_ics = {f"val_ic_{i+1}": X_border[i] for i in range(n_border)}

outside_ics = {f"val_ic_{i+1}": X_outside[i] for i in range(n_outside)}

outside50_ics = {f"val_ic_{i+1}": X_outside50[i] for i in range(n_outside50)}

# ============================================================
# Generate synthetic datasets
# ============================================================

inside_experiments = list(range(1, n_inside + 1))
border_experiments = list(range(1, n_border + 1))
outside_experiments = list(range(1, n_outside + 1))
outside50_experiments = list(range(1, n_outside50 + 1))

inside_data, inside_truth = generate_data(inside_experiments, inside_ics)

border_data, border_truth = generate_data(border_experiments, border_ics)

outside_data, outside_truth = generate_data(outside_experiments, outside_ics)

outside50_data, outside50_truth = generate_data(outside50_experiments, outside50_ics)

assert np.all(X_inside >= lower_bound)
assert np.all(X_inside <= upper_bound)
assert all(np.any(x > upper_bound) for x in X_outside)
assert all(np.any(x > upper_bound) for x in X_outside50)

# ============================================================
# DataFrames for inspection
# ============================================================

df_inside = pd.DataFrame(X_inside, columns=["A0", "B0", "C0", "D0"])

df_border = pd.DataFrame(X_border, columns=["A0", "B0", "C0", "D0"])

df_outside = pd.DataFrame(X_outside, columns=["A0", "B0", "C0", "D0"])

df_outside50 = pd.DataFrame(X_outside50, columns=["A0", "B0", "C0", "D0"])

def save_validation_data(filename, noisy_data, truth_data, initial_conditions):

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    np.savez(filename,

        **{k: np.array(v)
           for k, v in noisy_data.items()},

        **{f"no_noise_{k}": np.array(v)
           for k, v in truth_data.items()},

        **{f"ic_{k}": np.array(v)
           for k, v in initial_conditions.items()}
    )

save_validation_data(f"{VALIDATION_DIR}/validation_inside.npz", inside_data, inside_truth, inside_ics)

save_validation_data(f"{VALIDATION_DIR}/validation_border.npz", border_data, border_truth, border_ics)

save_validation_data(f"{VALIDATION_DIR}/validation_outside.npz", outside_data, outside_truth, outside_ics)

save_validation_data(f"{VALIDATION_DIR}/validation_outside50.npz", outside50_data, outside50_truth, outside50_ics)

# ============================================================
# Summary
# ============================================================

print("\nINSIDE")
print(df_inside.head())

print("\nBORDER")
print(df_border.head())

print("\nOUTSIDE")
print(df_outside.head())

print("\nOUTSIDE")
print(df_outside50.head())

print("\nRanges")

print(f"Inside  : min={X_inside.min(axis=0)}, "f"max={X_inside.max(axis=0)}")

print(f"Border  : min={X_border.min(axis=0)}, "f"max={X_border.max(axis=0)}")

print(f"Outside 20% : min={X_outside.min(axis=0)}, "f"max={X_outside.max(axis=0)}")

print(f"Outside 50% : min={X_outside50.min(axis=0)}, "f"max={X_outside50.max(axis=0)}")

print("\nDatasets generated successfully.")