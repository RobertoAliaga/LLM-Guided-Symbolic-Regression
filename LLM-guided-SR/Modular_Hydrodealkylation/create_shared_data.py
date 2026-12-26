import argparse
import os

from config import EXPERIMENTS_TO_RUN, SHARED_DATA_DIR
from data_generation import (
    build_initial_conditions,
    generate_data,
    load_synthetic_data,
    save_synthetic_data,
)
from result_saver import save_experiment_data_json


def main(experiments=None):
    os.makedirs(SHARED_DATA_DIR, exist_ok=True)
    data_file = f"{SHARED_DATA_DIR}/synthetic_data_step1.npz"

    existing_in_silico_data, existing_no_noise_data = load_synthetic_data(data_file)
    if existing_in_silico_data:
        print(f"Loaded existing shared synthetic data from {data_file}")
    else:
        print(f"No existing shared data found at {data_file}")

    if experiments is None:
        experiments = EXPERIMENTS_TO_RUN

    initial_conditions = build_initial_conditions(experiments)
    missing_experiments = [
        exp for exp in experiments if f"exp_{exp}" not in existing_in_silico_data
    ]

    if missing_experiments:
        print(f"Generating shared data for experiments: {missing_experiments}")
        new_in_silico_data, new_no_noise_data = generate_data(missing_experiments, initial_conditions)
        existing_in_silico_data.update(new_in_silico_data)
        existing_no_noise_data.update(new_no_noise_data)
        save_synthetic_data(data_file, existing_in_silico_data, existing_no_noise_data)
        print(f"Saved shared synthetic data to {data_file}")
    else:
        print(f"All requested experiments already present: {experiments}")

    shared_json_path = os.path.join(SHARED_DATA_DIR, "synthetic_data_step1.json")
    save_experiment_data_json(
        output_path=shared_json_path,
        in_silico_data=existing_in_silico_data,
        no_noise_data=existing_no_noise_data,
        initial_conditions=initial_conditions,
        experiments=experiments,
        metadata={
            "source": "create_shared_data",
            "experiments_requested": experiments,
        },
    )
    print(f"Saved shared experiment JSON to {shared_json_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the shared Step 1 synthetic data archive without running the full pipeline."
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default=None,
        help="Comma-separated list of experiment numbers to generate (default: all EXPERIMENTS_TO_RUN)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    experiments = None
    if args.experiments:
        experiments = [int(x.strip()) for x in args.experiments.split(",") if x.strip()]
    main(experiments=experiments)
