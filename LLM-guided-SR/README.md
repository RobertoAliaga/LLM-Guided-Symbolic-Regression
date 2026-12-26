# LLM-guided symbolic regression pipelines

This folder contains the modular Python pipelines for the project's six kinetic
model case studies: Bioprocess, nitrous oxide decomposition, hydrodealkylation,
anonymised hydrodealkylation, isomerisation, and surface-catalysed reaction.

Each `Modular_*` subfolder has a `config.py` for experiment settings and a
`main.py` entry point for its symbolic-regression workflow. Review the
case-specific README before running a pipeline. The separate LLM prompt scripts
are in [`LLM Prompts/`](../LLM%20Prompts/).
