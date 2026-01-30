import os
import torch
import pandas as pd
from typing import Dict, List

from src.utils.json_utils import load_json
from src.evaluators.metric import classification_report_with_topk
from src.models.r3.config import R3Config
from src.data_module import PrimeVulDataModule


# --- Configuration ---
TAIL_THRESHOLD = 0.1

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


def get_tail_cwe_types(data_module: PrimeVulDataModule, threshold: float) -> List[str]:
    """Identifies tail CWE types based on training data frequency."""
    dataset = data_module.get_dataset(data_module.balanced_train_indices)
    y_true = torch.tensor([data_module.cwe_id_to_index[item["cwe_id"]] for item in dataset])
    
    classes, counts = torch.unique(y_true, return_counts=True)
    sorted_indices = torch.argsort(counts)
    
    cumulative_ratios = torch.cumsum(counts[sorted_indices], dim=0) / counts.sum()
    mask = cumulative_ratios <= threshold
    
    return [str(c.item()) for c in classes[sorted_indices][mask]]


def create_cwe_sheets(data_module: PrimeVulDataModule, results: List, num_classes: int) -> Dict[str, List[Dict]]:
    """Creates a sheet for each CWE type with method results."""
    cwe_info = data_module.cwe_info[:config.num_classes]
    cwe_ids = [cwe_info[i]["id"] for i in range(len(cwe_info))]
    cwe_indices = [str(data_module.cwe_id_to_index[cwe_id]) for cwe_id in cwe_ids]
    sheets = {cwe_index: [] for cwe_index in cwe_indices}
    for cwe_index in cwe_indices:
        for method_name, result in results:
            sheets[cwe_index].append({
                "method": method_name,
                "accuracy": result[cwe_index]["accuracy"],
                "precision": result[cwe_index]["precision"],
                "recall": result[cwe_index]["recall"],
                "f1-score": result[cwe_index]["f1-score"],
                "support": result[cwe_index]["support"],
            })
    return sheets


def calculate_tail_averages(sheets: Dict[str, List[Dict]], tail_cwe_types: List[str], results: List) -> List[Dict]:
    """Calculates average metrics over tail CWE types."""
    # Initialize average sheet structure
    method_names = [method_name for method_name, _ in results]
    method_averages = {
        method_name: {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support_total": 0
        }
        for method_name in method_names
    }
    
    # Add up metrics over tail CWE types
    for cwe_index in tail_cwe_types:
        for row in sheets[cwe_index]:
            method_name = row["method"]
            support = row["support"]
            method_averages[method_name]["accuracy"] += row["accuracy"] * support
            method_averages[method_name]["precision"] += row["precision"] * support
            method_averages[method_name]["recall"] += row["recall"] * support
            method_averages[method_name]["f1-score"] += row["f1-score"] * support
            method_averages[method_name]["support_total"] += support
    
    # Average the metrics
    for method_name in method_names:
        support_total = method_averages[method_name]["support_total"]
        
        if support_total > 0:
            method_averages[method_name]["accuracy"] /= support_total
            method_averages[method_name]["precision"] /= support_total
            method_averages[method_name]["recall"] /= support_total
            method_averages[method_name]["f1-score"] /= support_total
    
    # Save into a sheet
    average_sheet = []
    for method_name in method_names:
        entry = {"method": method_name}
        entry.update({
            "accuracy": method_averages[method_name]["accuracy"],
            "precision": method_averages[method_name]["precision"],
            "recall": method_averages[method_name]["recall"],
            "f1-score": method_averages[method_name]["f1-score"],
            "support_total": method_averages[method_name]["support_total"],
        })
        average_sheet.append(entry)
    
    return average_sheet


if __name__ == "__main__":
    # 1. Setup dataset and ground truth
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    dataset = data_module.get_dataset(data_module.balanced_test_indices)
    y_true = torch.tensor([data_module.cwe_id_to_index[item["cwe_id"]] for item in dataset])
    
    # 2. Get the results of different baselines and R3
    results = []
    for method_name, path in RESULT_PATHS.items():
        y_pred = get_method_predictions(method_name, path, dataset, config.num_classes)
        result = classification_report_with_topk(y_true, y_pred, labels=range(config.num_classes))
        results.append((method_name, result))
    
    # 3. Get tail CWE types from training dataset
    tail_cwe_types = get_tail_cwe_types(data_module, TAIL_THRESHOLD)
    
    # 4. Create sheet for each CWE type
    sheets = create_cwe_sheets(data_module, results, config.num_classes)
    
    # 5. Get average sheet over tail cwe types
    result = calculate_tail_averages(sheets, tail_cwe_types, results)
    
    # 6. Save into csv
    output_dir = "results/summary"
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(result)
    df.to_csv(f"{output_dir}/tail_analysis.csv", index=False)
