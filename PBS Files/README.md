# PBS job scripts

This folder contains PBS batch-job launchers grouped by case study and
ablation. Each subfolder corresponds to the similarly named directory under
[`LLM Prompts/`](../LLM%20Prompts/). The scripts request HPC resources, load
the runtime modules, and launch their associated prompt scripts.

Review the resource requests, module names, virtual-environment path, and
working-directory assumptions for your cluster before submitting a job.
