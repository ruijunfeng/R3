import os
from tqdm import tqdm
from typing import List, Dict
from collections import Counter, OrderedDict

import torch
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

from src.utils.json_utils import load_json, save_json, load_jsonl
from src.utils.data_split_utils import generate_splits
from src.utils.diff_utils import get_diff_regions
from src.utils.cwe_utils import get_cwe_name, get_cwe_description

class PrimeVulDataModule():
    def __init__(
        self, 
        config
    ):
        """Initialize the DataModule for dataset processing.
        
        Args:
            config: Configuration object containing parameters for data processing.
        """
        # 1. initialize the dataset and directories
        self.config = config
        self._prepare_dataset_and_directory()
        # 2. initialize valid_indices to exclude non-valid samples
        self._generate_valid_indices()
        # 3. generate cwe_info based on the valid samples
        self._generate_cwe_info()
        # 4. filter dataset to include only that meet min_func_tokens and max_func_tokens
        self._generate_valid_func_length_indices()
        # 5. filter dataset to include only that meet the top_k_vulnerability criteria
        self._generate_valid_cwe_indices()
        # 6. cut into subsets
        self._generate_splits()
        # 7. make each subset balanced
        self._generate_balanced_splits()
    
    def _prepare_dataset_and_directory(self):
        """Prepares the PrimeVul dataset by loading cwe info and formatting into paired dicts.
        Each pair consists of two consecutive dicts, where the first is vulnerable and second is secure.
        """
        def generate_cwe_info(dataset: Dict):
            if os.path.exists(f"{self.augmentations_output_directory}/cwe_names.json") and os.path.exists(f"{self.augmentations_output_directory}/cwe_descriptions.json"):
                self.cwe_names = load_json(f"{self.augmentations_output_directory}/cwe_names.json")
                self.cwe_descriptions = load_json(f"{self.augmentations_output_directory}/cwe_descriptions.json")
            else:
                # Get cwe counts
                cwe_counts = Counter([sample["cwe"][0] for sample in dataset])
                # Get cwe names and corresponding descriptions
                self.cwe_names = {}
                self.cwe_descriptions = {}
                for cwe_id in tqdm(cwe_counts.keys()):
                    id = cwe_id.split("-")[-1]
                    self.cwe_names[cwe_id] = get_cwe_name(id)
                    self.cwe_descriptions[cwe_id] = get_cwe_description(id)
                # Sort them based on the cwe_counts
                self.cwe_names = dict(sorted(self.cwe_names.items(), key=lambda item: cwe_counts[item[0]], reverse=True))
                self.cwe_descriptions = dict(sorted(self.cwe_descriptions.items(), key=lambda item: cwe_counts[item[0]], reverse=True))
                # Save them to json files
                augmentations_output_directory = "datasets/processed/primevul/data_augmentation"
                save_json(f"{augmentations_output_directory}/cwe_names.json", self.cwe_names)
                save_json(f"{augmentations_output_directory}/cwe_descriptions.json", self.cwe_descriptions)
            # Add them into the dataset
            for i in range(len(dataset)):
                dataset[i]["cwe_name"] = self.cwe_names[dataset[i]["cwe"][0]]
                dataset[i]["cwe_description"] = self.cwe_descriptions[dataset[i]["cwe"][0]]
            return dataset
        
        def generate_pair_dicts(dataset: Dict):
            return [{"index": str(int(i/2)), "func_before": dataset[i], "func_after": dataset[i+1]} for i in range(0, len(dataset), 2)]
        
        self.statistics_output_directory = f"datasets/processed/primevul/data_statistics"
        self.indices_output_directory = f"datasets/processed/primevul/data_splits/{self.config.max_func_tokens}"
        self.augmentations_output_directory = f"datasets/processed/primevul/data_augmentation"
        os.makedirs(self.statistics_output_directory, exist_ok=True) # create the directory if not exists
        os.makedirs(self.indices_output_directory, exist_ok=True) # create the directory if not exists
        os.makedirs(self.augmentations_output_directory, exist_ok=True) # create the directory if not exists
        dataset = load_jsonl("datasets/raw/primevul/primevul_train_paired.jsonl") + \
                load_jsonl("datasets/raw/primevul/primevul_valid_paired.jsonl") + \
                load_jsonl("datasets/raw/primevul/primevul_test_paired.jsonl")
        self.dataset = generate_pair_dicts(generate_cwe_info(dataset))
    
    def _generate_valid_indices(self):
        """Generates valid_indices that meet following three condistions:
        1. Non-empty cwe_description for both func_before and func_after (excluding CWE-CATEGORY and NVD-CWE-Other).
        2. All attributes within each pair are the same.
        3. Each attribute within each pair has a valid non-empty value.
        """
        attributes = ["project", "commit_id", "project_url", "commit_url", "commit_message", "cwe", "cve", "cve_desc", "nvd_url"]
        self.valid_indices = []
        for i in range(0, len(self.dataset)):
            if self.dataset[i]["func_before"]["cwe_description"] is not None and self.dataset[i]["func_after"]["cwe_description"] is not None and \
                all(self.dataset[i]["func_before"][attribute] == self.dataset[i]["func_after"][attribute] for attribute in attributes) and \
                    all((len(self.dataset[i]["func_before"][attribute]) > 0 and len(self.dataset[i]["func_after"][attribute]) > 0) for attribute in attributes): 
                self.valid_indices.append(i)
    
    def _generate_cwe_info(self):
        """Generate cwe_info in the same order as the frequency of vulnerability types,
        with each entry containing the id, name, description, and count."""
        # Create counts of cwe_id
        cwe_counts = []
        for index in self.valid_indices:
            item = self.dataset[index]
            cwe_counts.append(item["func_before"]["cwe"][0])
        cwe_counts = Counter(cwe_counts)
        # Create a list with same order as cwe_counts (by frequency, most common first)
        self.cwe_info = [
            {
                "id": cwe_id,
                "name": self.cwe_names[cwe_id], 
                "description": self.cwe_descriptions[cwe_id],
                "count": count,
            }
            for cwe_id, count in cwe_counts.most_common()
        ]
        self.cwe_id_to_index = OrderedDict((cwe_info["id"], index) for index, cwe_info in enumerate(self.cwe_info))
        self.index_to_cwe_id = OrderedDict((index, cwe_info["id"]) for index, cwe_info in enumerate(self.cwe_info))
    
    def _get_func_length(
        self, 
        item: Dict
    ):
        """Returns the length of the function in the item.
        The maximum length is taken between the two functions.
        
        Args:
            item (Dict): A dictionary containing the function before and after modification.
            
        Returns:
            int: The maximum length of the function before and after modification.
        """
        return max(len(self.tokenizer(item["func_before"]["func"]).input_ids), len(self.tokenizer(item["func_after"]["func"]).input_ids))
    
    def _generate_valid_func_length_indices(self):
        """Generates valid_func_length_indices where the function meet the max_func_tokens and min_func_tokens criteria.
        If the indices already exist, it loads them from the file.
        If not, it generates the indices and saves them to the file.
        """
        if os.path.exists(f"{self.indices_output_directory}/valid_func_length_indices.json"):
            self.valid_func_length_indices = load_json(f"{self.indices_output_directory}/valid_func_length_indices.json")
        else:
            # include sample that meet max_func_tokens and min_func_tokens
            # a. load the tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B")
            # b. load the func_lengths.json file
            if os.path.exists(f"{self.statistics_output_directory}/func_lengths.json"):
                # if exists, read the function length distribution
                func_lengths = load_json(f"{self.statistics_output_directory}/func_lengths.json")
            else:
                # if not, generate the function length distribution
                func_lengths = []
                for item in self.dataset:
                    func_lengths.append(self._get_func_length(item))
                save_json(os.path.join(f"{self.statistics_output_directory}", "func_lengths.json"), func_lengths)
            # c. filter the dataset to include only that meet min_func_tokens and max_func_tokens
            self.valid_func_length_indices = [i for i in self.valid_indices if (func_lengths[i] >= self.config.min_func_tokens and func_lengths[i] <= self.config.max_func_tokens)]
            save_json(f"{self.indices_output_directory}/valid_func_length_indices.json", self.valid_func_length_indices)
    
    def _generate_valid_cwe_indices(self):
        """Generates valid_cwe_indices where the function meet the num_classes most frequent vulnerability types criteria.
        If the indices already exist, it loads them from the file.
        If not, it generates the indices and saves them to the file.
        """
        if os.path.exists(f"{self.indices_output_directory}/valid_cwe_indices.json"):
            self.valid_cwe_indices = load_json(f"{self.indices_output_directory}/valid_cwe_indices.json")
        else:
            num_classes = [cwe_info["id"] for cwe_info in self.cwe_info[:self.config.num_classes]]
            self.valid_cwe_indices = [i for i in self.valid_func_length_indices if self.dataset[i]["func_before"]["cwe"][0] in num_classes]
            save_json(f"{self.indices_output_directory}/valid_cwe_indices.json", self.valid_cwe_indices)
    
    def _generate_splits(self):
        """Generates train, validation, and test splits based on the valid_cwe_indices.
        If the splits already exist, it loads them from the file.
        If not, it generates the splits and saves them to the file.
        """
        if os.path.exists(f"{self.indices_output_directory}/test_indices.json"):
            self.train_indices = load_json(f"{self.indices_output_directory}/train_indices.json")
            self.val_indices = load_json(f"{self.indices_output_directory}/val_indices.json")            
            self.test_indices = load_json(f"{self.indices_output_directory}/test_indices.json")
        else:
            self.train_indices, self.test_indices = generate_splits(
                self.valid_cwe_indices, 
                test_ratio=0.2, 
                random_state=42,
            )
            self.train_indices, self.val_indices = generate_splits(
                self.train_indices, 
                test_ratio=0.2, 
                random_state=42,
            )
            save_json(f"{self.indices_output_directory}/train_indices.json", self.train_indices)
            save_json(f"{self.indices_output_directory}/val_indices.json", self.val_indices)
            save_json(f"{self.indices_output_directory}/test_indices.json", self.test_indices)
    
    def _generate_balanced_splits(self):
        """PrimeVul is inherently balanced as it contains pairs of functions before and after modification."""
        self.balanced_train_indices = self.train_indices
        self.balanced_val_indices = self.val_indices
        self.balanced_test_indices = self.test_indices
    
    def get_dataset(
        self, 
        indices: List
    ):
        """Returns a dataset based on the provided indices.
        
        Args:
            indices (List): List of indices to select from the dataset.
            
        Returns:
            dataset (List[Dict]): A list of dictionaries, each is a vulnerable function with its attributes.
        """
        dataset = []
        for index in indices:
            item = self.dataset[index]
            dataset.append({
                "index": item["index"],
                "func": item["func_before"]["func"],
                "patch": get_diff_regions(item["func_before"]["func"], item["func_after"]["func"]),
                "cwe_id": item["func_before"]["cwe"][0], # only one cwe id is assigned to each function in PrimeVul
                "cwe_name": item["func_before"]["cwe_name"],
                "cwe_description": item["func_before"]["cwe_description"],
                "target": item["func_before"]["target"],
            })
        return dataset
