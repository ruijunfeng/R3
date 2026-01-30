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
    "Reranker w/o rewriter": "results/r3/reranker/predictions.json",
    "Retriever w/o rewriter": "results/r3/retriever/predictions.json",
    "R3 w/o reranker": "results/r3/retriever/predictions.json",
    "R3 w/o rewriter": "results/r3/reranker/predictions.json",
    "R3": "results/r3/reranker/predictions.json",
}


def get_method_predictions(method_name: str, path: Dict, dataset: List, num_classes: int) -> torch.Tensor:
    """Loads predictions from JSON, handling specific method quirks."""
    predictions = load_json(path)
    preds = []
    
    for item in dataset:
        if method_name == "Reranker w/o rewriter":
            y_pred = predictions["reranker_no_rewriter"][item["index"]]["y_pred"]
        elif method_name == "Retriever w/o rewriter":
            logits = torch.tensor(predictions["retriever_no_rewriter"][item["index"]][:num_classes])
            y_pred = torch.argsort(logits, descending=True, stable=True).tolist()
        elif method_name == "R3 w/o reranker":
            logits = torch.tensor(predictions["r3_no_reranker"][item["index"]][:num_classes])
            y_pred = torch.argsort(logits, descending=True, stable=True).tolist()
        elif method_name == "R3 w/o rewriter":
            y_pred = predictions["r3_no_rewriter"][item["index"]]["y_pred"]
        else:
            y_pred = predictions["r3"][item["index"]]["y_pred"]
        
        preds.append(y_pred)
    
    return torch.tensor(preds)

if __name__ == "__main__":
    # 1. Setup dataset and ground truth
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    dataset = data_module.get_dataset(
        data_module.balanced_train_indices + \
        data_module.balanced_val_indices + \
        data_module.balanced_test_indices
    )
    y_true = torch.tensor([data_module.cwe_id_to_index[item["cwe_id"]] for item in dataset])
    
    # 2. Save the results of different ablation settings
    results = []
    for method_name, path in RESULT_PATHS.items():
        y_pred = get_method_predictions(method_name, path, dataset, config.num_classes)
        result = calculate_classfication_metrics(y_true, y_pred)
        results.append((method_name, result))
    
    # 3. Convert into dataframe
    df = pd.DataFrame([r for _, r in results], index=[name for name, _ in results])
    
    # 4. Save as csv
    output_dir = "results/summary"
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(f"{output_dir}/ablation_study.csv")
