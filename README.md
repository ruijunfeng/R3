# R3: An Open-Set Semantic Search Paradigm for Robust Code Vulnerability Type Classification

This project implements **R3**, an open-set semantic matching paradigm for robust code vulnerability type classification through a **R**ewriter, **R**etriever, and **R**eranker pipeline. The dataset used in this project is [**PrimeVul**](https://dl.acm.org/doi/10.1109/ICSE55347.2025.00038) from ICSE 2025.

To facilitate easy access, the dataset is included in the `datasets/` folder. Furthermore, considering potential hardware constraints, we have pre-computed and stored all experimental results in the `results/` folder for direct verification without re-running the full pipeline or reproducing the baseline setups.

## Project Structure

The project directory is organized as follows:

- `datasets/`: Contains the PrimeVul dataset for testing.
- `results/`: Contains the prediction results from R3 and baselines.
- `src/`: Includes source code and scripts to reproduce the results of R3 and the research questions.

## Software Environment

We recommend using a conda virtual environment to manage dependencies.
Please refer to `requirements.txt` for the necessary dependencies.

```bash
# Create a virtual environment
conda create -n r3_env python=3.12.11 cudatoolkit=11.8.0 cudnn=8.9.2.26

# Activate the virtual environment
conda activate r3_env

# Install dependencies
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Usage

This section describes how to run the R3 pipeline and reproduce the results in research questions.

### 1. Research Questions
Use the following scripts to reproduce the result sheets and visualizations in the paper:

```bash
# RQ1: How effective is each module within R3?
python -m src.research_questions.ablation_study

# RQ2: How does R3 compare to state-of-the-art code vulnerability classification methods regarding performance and computational overhead?
python -m src.research_questions.performance_analysis

# RQ3: Does R3 maintain consistent performance when handling tail CWE types?
python -m src.research_questions.tail_analysis

# RQ4: To what extent does the R3 Rewriter improve the semantic alignment between code snippets and their corresponding CWE types?
python -m src.research_questions.similarity_analysis
```

### 2. R3 Pipeline
Run the following commands sequentially to execute the Rewriter, Retriever, Reranker pipeline:

```bash
# Step 1: Rewriter
python -m src.models.r3.rewriter

# Step 2: Retriever
python -m src.models.r3.retriever

# Step 3: Reranker
python -m src.models.r3.reranker
```
