"""
Utilities for saving experiment data and evaluation results to JSON files.
This keeps a latest snapshot and a cumulative history for each run.
"""

import datetime as dt
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from config import BASE_DIR, SHARED_DATA_DIR, SPECIES


def _make_json_safe(value: Any) -> Any:
    """Convert numpy and other non-JSON-native values to JSON-safe types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _resolve_output_path(output_path: Optional[str]) -> str:
    if output_path is None:
        output_path = os.path.join(BASE_DIR, "Global", "experiment_data.json")
    if not os.path.isabs(output_path):
        output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    return output_path


def write_json_file(output_path: str, payload: Dict[str, Any]) -> str:
    """Write a JSON payload to disk with indentation."""
    output_path = _resolve_output_path(output_path)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(_make_json_safe(payload), handle, indent=4)
    return output_path


def save_experiment_data_json(
    output_path: Optional[str] = None,
    in_silico_data: Optional[Dict[str, np.ndarray]] = None,
    no_noise_data: Optional[Dict[str, np.ndarray]] = None,
    initial_conditions: Optional[Dict[str, Any]] = None,
    experiments: Optional[List[int]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Persist experiment data for each experiment to a JSON file."""
    payload: Dict[str, Any] = {
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
        "base_dir": BASE_DIR,
        "shared_data_dir": SHARED_DATA_DIR,
        "experiments": {},
    }

    if metadata:
        payload["metadata"] = _make_json_safe(metadata)

    if experiments is None:
        experiments = []
        if in_silico_data:
            experiments = [int(key.split("_")[1]) for key in in_silico_data.keys() if key.startswith("exp_")]
        if not experiments and no_noise_data:
            experiments = [int(key.split("_")[1]) for key in no_noise_data.keys() if key.startswith("exp_")]

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        observed_conc = in_silico_data.get(exp_key, []) if in_silico_data else []
        noisy_series = {}

        if isinstance(observed_conc, np.ndarray):
            if observed_conc.ndim == 1:
                variable_name = SPECIES[0] if SPECIES else "variable_1"
                noisy_series[variable_name] = _make_json_safe(observed_conc)
            else:
                for idx, values in enumerate(observed_conc):
                    variable_name = SPECIES[idx] if idx < len(SPECIES) else f"var_{idx + 1}"
                    noisy_series[variable_name] = _make_json_safe(values)
        elif isinstance(observed_conc, (list, tuple)):
            for idx, values in enumerate(observed_conc):
                variable_name = SPECIES[idx] if idx < len(SPECIES) else f"var_{idx + 1}"
                noisy_series[variable_name] = _make_json_safe(values)
        else:
            noisy_series = _make_json_safe(observed_conc)

        payload["experiments"][exp_key] = {
            "experiment": int(exp_num),
            "observed_concentrations": noisy_series,
        }

    if initial_conditions is not None:
        payload["initial_conditions"] = _make_json_safe(initial_conditions)

    return write_json_file(output_path or os.path.join(BASE_DIR, "Global", "experiment_data.json"), payload)


def save_model_evaluation_snapshot(
    results: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    experiments: Optional[List[int]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Save the latest evaluation results as a JSON snapshot."""
    payload: Dict[str, Any] = {
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
        "experiments": experiments or [],
        "results": _make_json_safe(results),
    }
    if metadata:
        payload["metadata"] = _make_json_safe(metadata)
    return write_json_file(output_path or os.path.join(BASE_DIR, "Global", "model_evaluation_results.json"), payload)