# LLM Prompts

This folder contains standalone LLM scripts grouped by case study and ablation:
`1_HoT`, `2_DoNO`, `3_SI`, `4_Bio`, `5_Surf`, `6_Anon`, and `7_Ablation`.
The scripts are separate from the symbolic-regression `main.py` entry points.
Review a script's model, input/output paths, dependencies, and model-access
configuration before running it. Do not commit access tokens or other secrets.

The corresponding HPC job launchers are in [`PBS Files/`](../PBS%20Files/).
