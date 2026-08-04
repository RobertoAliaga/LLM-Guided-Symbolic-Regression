# LLM-Guided Symbolic Regression for Efficient and Interpretable Kinetic Model Discovery

This repository uses the ADoK-S framework of Carvalho Servia, M., Sandoval, I., Hellgardt, K., Hii, K., Zhang, D., and del Rio Chanona, A. (2023) as a backbone for an LLM-guided model discovery workflow.

This version is a modularized implementation of our kinetic model discovery workflow developed for this project.

Suggested order:
1. Choose a case study within LLM-guided-SR/.
2. Open the corresponding folder, such as Modular_Bioprocess or Modular_Hydrodealkylation, and begin with config.py and main.py.
3. Review the scripts for data generation, modeling, evaluation, and visualization.
4. Use the scripts in LLM Prompts/ to run the LLM-guided experiments.
5. Consult the Results/ folder to inspect the generated outputs and figures.

To run the project, install the dependencies from requirements.txt or environment.yml.

## License

This project is licensed under the Apache License 2.0.

This repository includes modified components from the ADoK framework:
Carvalho Servia et al. (2023), licensed under the Apache License 2.0.
