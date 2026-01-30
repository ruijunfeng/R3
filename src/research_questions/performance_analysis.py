import os
import torch
import pandas as pd
from typing import Dict, List

from src.utils.json_utils import load_json
from src.evaluators.metric import calculate_classfication_metrics
from src.models.r3.config import R3Config
from src.data_module import PrimeVulDataModule


# --- Configuration ---
RESULT_PATHS = {
    "CodeGPT": "results/codegpt/predictions.json",
    "CodeBERT": "results/codebert/predictions.json",
    "GraphCodeBERT": "results/graphcodebert/predictions.json",
    "Qwen2.5-Coder":"results/qwen2.5/predictions.json",
    "LIVABLE": "results/livable/predictions.json",
    "HCL": "results/hcl/predictions.json",
    "MCQ": "results/mcq/predictions.json",
    "Bi-Encoder": "results/r3/retriever/predictions.json",
    "R3": "results/r3/reranker/predictions.json",
}

TIME_PATHS = {
    "CodeGPT": "results/codegpt/times.json",
    "CodeBERT": "results/codebert/times.json",
    "GraphCodeBERT": "results/graphcodebert/times.json",
    "Qwen2.5-Coder":"results/qwen2.5/times.json",
    "LIVABLE": "results/livable/times.json",
    "HCL": "results/hcl/times.json",
    "MCQ": "results/mcq/times.json",
    "Bi-Encoder": "results/r3/retriever/times.json",
    "R3": {
        "rewriter": "results/r3/rewriter/times.json",
        "retriever": "results/r3/retriever/times.json",
        "reranker": "results/r3/reranker/times.json"
    },
}


def get_method_predictions(method_name: str, path: Dict, dataset: List, num_classes: int) -> torch.Tensor:
    """Loads predictions from JSON, handling specific method quirks."""
    predictions = load_json(path)
    preds = []
    
    for item in dataset:
        if method_name == "R3":
            y_pred = predictions["r3"][item["index"]]["y_pred"]
        elif method_name == "Bi-Encoder":
            logits = torch.tensor(predictions["retriever_no_rewriter"][item["index"]][:num_classes])
            y_pred = torch.argsort(logits, descending=True, stable=True).tolist()
        else:
            y_pred = predictions[item["index"]]["y_pred"]
        
        preds.append(y_pred)
    
    return torch.tensor(preds)


def get_method_times(method_name: str, path: Dict) -> float:
    """Loads total times (minute) from JSON."""
    if method_name == "R3":
        rewriter_time = load_json(path["rewriter"])["test"]
        retriever_time = load_json(path["retriever"])["r3_no_reranker"]["test"]
        reranker_time = load_json(path["reranker"])["r3"]["test"]
        total_time = (rewriter_time + retriever_time + reranker_time) / 60
    elif method_name == "Bi-Encoder":
        retriever_time = load_json(path)["retriever_no_rewriter"]["test"]
        total_time = retriever_time / 60
    elif method_name == "MCQ":
        total_time = load_json(path)["test"] / 60
    else:
        train_time = load_json(path)["train"]
        test_time = load_json(path)["test"]
        total_time = (train_time + test_time) / 60
    return total_time


if __name__ == "__main__":
    # 1. Setup dataset and ground truth
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    dataset = data_module.get_dataset(data_module.balanced_test_indices)
    y_true = torch.tensor([data_module.cwe_id_to_index[item["cwe_id"]] for item in dataset])
    
    # 2. Save the results of different baselines and R3
    results = []
    for method_name, path in RESULT_PATHS.items():
        y_pred = get_method_predictions(method_name, path, dataset, config.num_classes)
        result = calculate_classfication_metrics(y_true, y_pred)
        result["total_time"] = get_method_times(method_name, TIME_PATHS[method_name])
        results.append((method_name, result))
    
    # 3. Convert into dataframe
    df = pd.DataFrame([r for _, r in results], index=[name for name, _ in results])
    
    # 4. Save as csv
    output_dir = "results/summary"
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(f"{output_dir}/performance_analysis.csv")
