# DASyR-LLM: Domain-Aware Symbolic Regression for Kinetic Model Discovery

### LLM-Guided Symbolic Regression for Efficient and Interpretable Kinetic Model Discovery

Kinetic model discovery is a key challenge in chemical engineering, where accurate rate expressions are essential for understanding and controlling chemical and biological processes. This repository contains the implementation of an LLM-guided symbolic regression (SR) framework for automated kinetic model discovery, integrating large language models (LLMs) into an iterative SR workflow to incorporate physicochemical knowledge into the search for interpretable kinetic models.

The framework combines SR-generated candidate models with LLM-based physicochemical critique and candidate generation, guiding the discovery process toward plausible kinetic expressions. Across four in silico case studies, the approach reduced the iterations required to identify the ground-truth model by 41.7–79.3% compared with a state-of-the-art SR framework, while maintaining equivalent predictive performance (R² > 0.98).

Suggested order:
1. Choose a case study within LLM-guided-SR/.
2. Open the corresponding folder, such as Modular_Bioprocess or Modular_Hydrodealkylation, and begin with config.py and main.py.
3. Review the scripts for data generation, modeling, evaluation, and visualization.
4. Use the scripts in LLM Prompts/ to run the LLM-guided experiments.
5. Consult the Results/ folder to inspect the generated outputs and figures.

To run the project, install the dependencies from requirements.txt or environment.yml.

## Reference

This repository uses the ADoK-S framework of Carvalho Servia, M., Sandoval, I., Hellgardt, K., Hii, K., Zhang, D., and del Rio Chanona, A. (2023) as a backbone for the symbolic regression component of this work. In this project, ADoK-S is used as a backbone for SR, and this repository implements a modularized version of the workflow for LLM-guided kinetic model discovery.

## License

This project is licensed under the Apache License 2.0.

This repository includes modified components from the ADoK framework:
Carvalho Servia et al. (2023), licensed under the Apache License 2.0.
