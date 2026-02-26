# Hybrid Symbolic Regression + LLMs for Kinetic Model Discovery

This repository is *under construction*. It has 5 main folders:
1. **ADOK+LLM**: Algorithms ADoK-W and ADoK-S for Automated Discovery of Kinetic Rate Models, based on symbolic regression. Original files come from Carvalho Servia, M., Sandoval, I., Hellgardt, K., Hii, K., Zhang, D., & del Rio Chanona, A. (2023). The Automated Discovery of Kinetic Rate Models – Methodological Frameworks. https://doi.org/10.48550/arxiv.2301.11356. *It still does not contain a fully implemented LLM-related step.*
2. **SiMBA+LLM**: Algorithm SiMBA for automated microkinetic model discovery, based on parallelized backtracing. Original files come from Carvalho Servia, M., Hii, K., Hellgardt, K., Zhang, D., & del Rio Chanona, A. (2025). Simplest Mechanism Builder Algorithm (SiMBA): An Automated Microkinetic Model Discovery Tool. https://doi.org/10.1039/D5SC01473E. *It still does not contain a fully implemented LLM-related step.*
3. **LLM Test Results**: Stores code and outputs for evaluating LLM performance. *.py* files contain functions that aim to obtain a certain response from an LLM, and .txt files contain their responses. 
4. **PBS Files**: scripts to run LLM-related experiments on the HPC of Imperial College London.
5. **Presentations**: Slides used in project progress and results meetings.

Current iterative code for ADoK-S: ADOK+LLM > ADoK-S > iterative_pipeline_with_opt.py

Current LLM call: LLM Test Results > LLM_call_ADoK_S_1.py
