import torch
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

def top_k_accuracy(
    y_true: torch.Tensor, 
    y_pred: torch.Tensor, 
    k: int,
):
    """Calculate top-k accuracy.
    
    Args:
        y_true (torch.Tensor): Ground truth labels of shape (num_samples,).
        y_pred (torch.Tensor): Predicted labels of shape (num_samples, num_classes).
        k (int): The 'k' in top-k accuracy.
    
    Returns:
        float: Top-k accuracy score.
    """
    correct = (y_pred[:, :k] == y_true.unsqueeze(1)).any(dim=1)
    return correct.float().mean().item()

def calculate_classfication_metrics(
    y_true: torch.Tensor, 
    y_pred: torch.Tensor,
):
    """Calculate classification metrics including top-k accuracy, accuracy, precision, recall, and F1 score.
    
    Args:
        y_true (torch.Tensor): Ground truth labels of shape (num_samples,).
        y_pred (torch.Tensor): Predicted labels of shape (num_samples, num_classes).
    
    Returns:
        result (dict): Dictionary containing calculated metrics.
    """
    # Calculate classification metrics
    accuracy = top_k_accuracy(y_true, y_pred, k=3)
    
    # Calculate weighted metrics
    precision = precision_score(y_true, y_pred[:, 0], average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred[:, 0], average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred[:, 0], average="weighted", zero_division=0)
    
    # Save results
    result = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1-score": f1,
    }
    
    return result

def classification_report_with_topk(
    y_true: torch.Tensor, 
    y_pred: torch.Tensor, 
    labels,
    k: int=3, 
):
    # Per-class classification report
    report = classification_report(y_true, y_pred[:, 0], labels=labels, zero_division=0, output_dict=True)
    
    # Remove overall accuracy, macro avg, weighted avg
    for key in ["accuracy", "macro avg", "weighted avg"]:
        report.pop(key, None)
    
    # Calculate the correctness for top-k predictions
    correct = (y_pred[:, :k] == y_true.unsqueeze(1)).any(dim=1)
    
    # Add top-k accuracy per class into the report
    for class_idx in labels:
        # Get the samples belonging to the current class
        class_acc = correct[y_true == class_idx].float().mean().item()
        # If nan then use 0.0
        if pd.isna(class_acc):
            class_acc = 0.0
        # Add to report
        report[f"{class_idx}"]["accuracy"] = class_acc
    
    return report

def calculate_similarity_metrics(
    code_similarity: torch.Tensor,
    exp_similarity: torch.Tensor,
):
    """
    Compute quantitative similarity metrics between two groups of cosine similarities.
    
    Args:
        code_similarity (torch.Tensor): (num_samples,) cosine similarities for code snippet and fix patch samples (w/o rewriter)
        exp_similarity (torch.Tensor): (num_samples,) cosine similarities for explanation samples (with rewriter)
    
    Returns:
        dict with mean, median, Mann–Whitney p-value, and Cohen’s d.
    """
    # Convert to float32 for consistency
    exp_similarity = exp_similarity.to(torch.float32)
    code_similarity = code_similarity.to(torch.float32)
    
    # Mean
    mean_code = code_similarity.mean().item()
    mean_exp = exp_similarity.mean().item()
    
    # Median
    median_code = code_similarity.median().item()
    median_exp = exp_similarity.median().item()
    
    # Mann–Whitney U test
    u_stat, p_value = mannwhitneyu(
        exp_similarity.numpy(), code_similarity.numpy(), alternative="two-sided"
    )
    
    # Cohen's d (difference in means / pooled std)
    nx, ny = len(exp_similarity), len(code_similarity)
    pooled_std = torch.sqrt(
        ((nx - 1) * exp_similarity.var(unbiased=True) + (ny - 1) * code_similarity.var(unbiased=True))
        / (nx + ny - 2)
    )
    cohens_d = ((mean_exp - mean_code) / pooled_std).item()
    
    return pd.DataFrame({
        "with rewriter": [mean_exp, median_exp, p_value, cohens_d],
        "w/o rewriter": [mean_code, median_code, "", ""],
        }, index=["mean cosine similarity", "median cosine similarity", "Mann–Whitney p-value", "Cohen’s d"])
