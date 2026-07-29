"""Compute validation metrics for Modular_Bioprocess models.

Calculates MAE, MSE (from sklearn), RMSE and R2 for each species
by comparing model predictions (from `model_CI.json`) against
validation data (npz files) located in the `VALIDATION_DIR` from
`config.py`.

Usage:
    python compute_validation_metrics.py [--models MODEL_JSON] [--data DATA_FILE] [--out OUT_CSV]

If --data is omitted the script will attempt to find the first
`.npz` file inside `VALIDATION_DIR`.
"""

import os
import json
import glob
import argparse
import numpy as np
import pandas as pd
from math import sqrt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import VALIDATION_DIR, SPECIES, STOICH_COEFFS
from rate_models import simulate_concentrations_from_rate


def load_models(models_file):
    with open(models_file) as f:
        return json.load(f)


def find_validation_files():
    if not os.path.exists(VALIDATION_DIR):
        raise FileNotFoundError(f"Validation directory not found: {VALIDATION_DIR}")
    patterns = ["*.npz", "*.csv"]
    files = []
    for p in patterns:
        files.extend(sorted(glob.glob(os.path.join(VALIDATION_DIR, p))))
    return files


def load_validation_data(data_file):
    """Return a dict of experiments: keys like 'exp_1' -> array shape (n_species, timesteps).

    For .npz files, filters to return only keys matching 'exp_*' (excludes no_noise_exp_* and ic_val_*).
    For .csv returns a single experiment named 'exp_1' mapping species columns (must match `SPECIES`).
    """
    if data_file.endswith(".npz"):
        data = np.load(data_file, allow_pickle=True)
        out = {}
        for key in data.files:
            # Filter: only include keys starting with 'exp_' (exclude no_noise_exp, ic_val, etc.)
            if key.startswith("exp_") and not key.startswith("no_noise_") and "ic_val" not in key:
                out[key] = data[key]
        return out
    elif data_file.endswith(".csv"):
        df = pd.read_csv(data_file)
        cols = [c for c in df.columns if c in SPECIES]
        if not cols:
            raise ValueError("CSV file does not contain species columns matching SPECIES in config")
        arr = df[cols].to_numpy().T
        return {"exp_1": arr}
    else:
        raise ValueError("Unsupported validation data format")


def build_optimized_equation(equation, param_names, param_values):
    eq = equation
    for name, val in zip(param_names, param_values):
        eq = eq.replace(name, str(val))
    return eq


def compute_metrics_for_model_on_data(model_name, model_info, validation_data, file_label=""):
    """Compute metrics for a single validation_data dict (one file).

    Returns list of records per experiment and aggregated per-file records.
    """
    equation = model_info["equation"]
    param_names = model_info.get("param_names", [])
    param_values = model_info.get("param_values", [])
    opt_eq = build_optimized_equation(equation, param_names, param_values)

    file_records = []
    # accumulators for per-file aggregation
    accum_true = {spec: [] for spec in SPECIES}
    accum_pred = {spec: [] for spec in SPECIES}

    for exp_key, observed in validation_data.items():
        try:
            if observed.ndim == 1:
                observed = observed.reshape(len(SPECIES), -1)
        except Exception:
            continue

        if observed.shape[0] != len(SPECIES):
            if observed.shape[1] == len(SPECIES):
                observed = observed.T
            else:
                continue

        z0 = observed[:, 0]
        pred = simulate_concentrations_from_rate(opt_eq, observed, STOICH_COEFFS, initial_condition=z0)

        # per-experiment accumulators
        y_true = {spec: [] for spec in SPECIES}
        y_pred = {spec: [] for spec in SPECIES}

        for i, spec in enumerate(SPECIES):
            true_vals = observed[i, :].ravel()
            pred_vals = pred[i, :].ravel()
            mask = np.isfinite(true_vals) & np.isfinite(pred_vals) & (np.abs(pred_vals) < 1e8) & (np.abs(true_vals) < 1e8)
            if not np.any(mask):
                continue
            y_true[spec].extend(true_vals[mask].tolist())
            y_pred[spec].extend(pred_vals[mask].tolist())
            accum_true[spec].extend(true_vals[mask].tolist())
            accum_pred[spec].extend(pred_vals[mask].tolist())

        # compute per-species metrics for this experiment
        for spec in SPECIES:
            yt = np.array(y_true[spec])
            yp = np.array(y_pred[spec])
            if yt.size == 0:
                mae = mse = rmse = r2 = np.nan
                ss_res = ss_tot = 0.0
            else:
                mae = mean_absolute_error(yt, yp)
                mse = mean_squared_error(yt, yp)
                rmse = sqrt(mse)
                r2 = r2_score(yt, yp)
                ss_res = float(np.sum((yt - yp) ** 2))
                ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))

            file_records.append({
                "model": model_name,
                "file": file_label,
                "exp": exp_key,
                "species": spec,
                "mae": float(mae),
                "mse": float(mse),
                "rmse": float(rmse),
                "r2": float(r2),
                "n_points": int(yt.size),
                "ss_res": ss_res,
                "ss_tot": ss_tot,
            })

        # overall across species for this experiment
        all_true = np.concatenate([np.array(y_true[s]) for s in SPECIES if len(y_true[s]) > 0]) if any(len(y_true[s]) for s in SPECIES) else np.array([])
        all_pred = np.concatenate([np.array(y_pred[s]) for s in SPECIES if len(y_pred[s]) > 0]) if any(len(y_pred[s]) for s in SPECIES) else np.array([])
        if all_true.size == 0:
            mae = mse = rmse = r2 = np.nan
            ss_res_all = ss_tot_all = 0.0
        else:
            mae = mean_absolute_error(all_true, all_pred)
            mse = mean_squared_error(all_true, all_pred)
            rmse = sqrt(mse)
            r2 = r2_score(all_true, all_pred)
            ss_res_all = float(np.sum((all_true - all_pred) ** 2))
            ss_tot_all = float(np.sum((all_true - np.mean(all_true)) ** 2))

        file_records.append({
            "model": model_name,
            "file": file_label,
            "exp": exp_key,
            "species": "ALL",
            "mae": float(mae),
            "mse": float(mse),
            "rmse": float(rmse),
            "r2": float(r2),
            "n_points": int(all_true.size),
            "ss_res": ss_res_all,
            "ss_tot": ss_tot_all,
        })

    # per-file aggregated metrics (across experiments in this file)
    for spec in SPECIES:
        yt = np.array(accum_true[spec])
        yp = np.array(accum_pred[spec])
        if yt.size == 0:
            mae = mse = rmse = r2 = np.nan
            ss_res = ss_tot = 0.0
        else:
            mae = mean_absolute_error(yt, yp)
            mse = mean_squared_error(yt, yp)
            rmse = sqrt(mse)
            r2 = r2_score(yt, yp)
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))

        file_records.append({
            "model": model_name,
            "file": file_label,
            "exp": "ALL_EXPS_IN_FILE",
            "species": spec,
            "mae": float(mae),
            "mse": float(mse),
            "rmse": float(rmse),
            "r2": float(r2),
            "n_points": int(yt.size),
            "ss_res": ss_res,
            "ss_tot": ss_tot,
        })

    # overall across species and experiments in this file
    all_true = np.concatenate([np.array(accum_true[s]) for s in SPECIES if len(accum_true[s]) > 0]) if any(len(accum_true[s]) for s in SPECIES) else np.array([])
    all_pred = np.concatenate([np.array(accum_pred[s]) for s in SPECIES if len(accum_pred[s]) > 0]) if any(len(accum_pred[s]) for s in SPECIES) else np.array([])
    if all_true.size == 0:
        mae = mse = rmse = r2 = np.nan
        ss_res_all = ss_tot_all = 0.0
    else:
        mae = mean_absolute_error(all_true, all_pred)
        mse = mean_squared_error(all_true, all_pred)
        rmse = sqrt(mse)
        r2 = r2_score(all_true, all_pred)
        ss_res_all = float(np.sum((all_true - all_pred) ** 2))
        ss_tot_all = float(np.sum((all_true - np.mean(all_true)) ** 2))

    file_records.append({
        "model": model_name,
        "file": file_label,
        "exp": "ALL_EXPS_IN_FILE",
        "species": "ALL",
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2),
        "n_points": int(all_true.size),
        "ss_res": ss_res_all,
        "ss_tot": ss_tot_all,
    })

    return file_records


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=os.path.join(os.path.dirname(__file__), "model_CI.json"))
    parser.add_argument("--out", default=None, help="Output CSV path. Defaults to VALIDATION_DIR/Metrics/validation_metrics_{models_basename}.csv")
    args = parser.parse_args(argv)

    models_file = args.models
    models = load_models(models_file)

    val_files = find_validation_files()
    if not val_files:
        raise FileNotFoundError(f"No validation files found in {VALIDATION_DIR}")

    # default out name based on models file
    if args.out:
        out_path = args.out
    else:
        base = os.path.splitext(os.path.basename(models_file))[0]
        out_path = os.path.join(VALIDATION_DIR, f"Metrics/validation_metrics_{base}.csv")

    print(f"Using models: {models_file}")
    print(f"Found {len(val_files)} validation files")

    all_records = []
    for vf in val_files:
        print(f"Processing validation file: {vf}")
        try:
            vdata = load_validation_data(vf)
            print(f"  Found {len(vdata)} exp_ entries")
        except Exception as e:
            print(f"  ⚠ Skipping {vf}: {e}")
            continue

        file_label = os.path.basename(vf)
        for model_name, model_info in models.items():
            print(f"  Evaluating model: {model_name}")
            recs = compute_metrics_for_model_on_data(model_name, model_info, vdata, file_label=file_label)
            all_records.extend(recs)

    # Aggregate across all files per model
    # group by model and species
    df = pd.DataFrame(all_records)
    agg_records = []
    for model_name in df['model'].unique():
        df_model = df[df['model'] == model_name]
        for species in df_model['species'].unique():
            rows = df_model[df_model['species'] == species]
            # Use only per-file aggregated rows to avoid double-counting (exp == 'ALL_EXPS_IN_FILE')
            valid = rows[(rows['n_points'] > 0) & (rows['exp'] == 'ALL_EXPS_IN_FILE')]
            if valid.empty:
                mae = mse = rmse = r2 = np.nan
                n_points = 0
            else:
                weights = valid['n_points'].to_numpy()
                # Weighted MAE
                mae = float(np.average(valid['mae'].to_numpy(), weights=weights))
                # Combine MSE from ss_res sums
                total_ss_res = float(valid['ss_res'].to_numpy().sum())
                n_points = int(weights.sum())
                mse = float(total_ss_res / n_points) if n_points > 0 else np.nan
                rmse = float(sqrt(mse)) if np.isfinite(mse) else np.nan
                # Combine R2 using summed SS_res and SS_tot
                total_ss_tot = float(valid['ss_tot'].to_numpy().sum())
                if total_ss_tot > 0:
                    r2 = float(1.0 - (total_ss_res / total_ss_tot))
                else:
                    r2 = np.nan

            agg_records.append({
                'model': model_name,
                'file': 'ALL_FILES',
                'exp': 'ALL',
                'species': species,
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'r2': r2,
                'n_points': n_points,
            })

    # append aggregated records and save
    if agg_records:
        df = pd.concat([df, pd.DataFrame(agg_records)], ignore_index=True, sort=False)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\n✓ Saved combined metrics to: {out_path}")

    # Generate a clean per-variable summary with breakdown by validation subset
    summary_by_variable = []
    for model_name in df['model'].unique():
        df_model = df[df['model'] == model_name]
        
        # Get unique validation files (subsets)
        validation_files = sorted(df_model[df_model['file'] != 'ALL_FILES']['file'].unique())
        
        # Add row for each species
        for species in sorted([s for s in df_model['species'].unique() if s != 'ALL']):
            # Overall (ALL_FILES)
            all_files_row = df_model[(df_model['file'] == 'ALL_FILES') & (df_model['exp'] == 'ALL') & (df_model['species'] == species)]
            if not all_files_row.empty:
                row = all_files_row.iloc[0]
                summary_by_variable.append({
                    'Model': row['model'],
                    'Variable': row['species'],
                    'Subset': 'ALL',
                    'MAE': f"{row['mae']:.6f}" if np.isfinite(row['mae']) else "N/A",
                    'MSE': f"{row['mse']:.6f}" if np.isfinite(row['mse']) else "N/A",
                    'RMSE': f"{row['rmse']:.6f}" if np.isfinite(row['rmse']) else "N/A",
                    'R²': f"{row['r2']:.6f}" if np.isfinite(row['r2']) else "N/A",
                    'N_Points': int(row['n_points']) if np.isfinite(row['n_points']) else 0,
                })
            
            # Per-subset (specific validation files)
            for vf in validation_files:
                subset_name = os.path.splitext(vf)[0]  # e.g., validation_border.npz -> validation_border
                subset_rows = df_model[(df_model['file'] == vf) & (df_model['exp'] == 'ALL_EXPS_IN_FILE') & (df_model['species'] == species)]
                if not subset_rows.empty:
                    row = subset_rows.iloc[0]
                    summary_by_variable.append({
                        'Model': row['model'],
                        'Variable': row['species'],
                        'Subset': subset_name,
                        'MAE': f"{row['mae']:.6f}" if np.isfinite(row['mae']) else "N/A",
                        'MSE': f"{row['mse']:.6f}" if np.isfinite(row['mse']) else "N/A",
                        'RMSE': f"{row['rmse']:.6f}" if np.isfinite(row['rmse']) else "N/A",
                        'R²': f"{row['r2']:.6f}" if np.isfinite(row['r2']) else "N/A",
                        'N_Points': int(row['n_points']) if np.isfinite(row['n_points']) else 0,
                    })

    df_summary = pd.DataFrame(summary_by_variable)
    summary_path = out_path.replace('.csv', '_by_variable.csv')
    if not df_summary.empty:
        df_summary.to_csv(summary_path, index=False)
        print(f"✓ Saved per-variable summary to: {summary_path}")
        print("\nPer-Variable Summary (by Validation Subset):")
        print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
