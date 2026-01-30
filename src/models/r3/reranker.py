import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time
from tqdm import trange

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.models.r3.config import R3Config
from src.data_module import PrimeVulDataModule
from src.utils.json_utils import load_json, save_json

class Reranker():
    def __init__(self, config: R3Config):
        # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_names["rewriter"],
            padding_side="left",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_names["rewriter"],
            dtype="auto",
            device_map="auto",
        ).eval()
        self.config = config
        
        # choice ids
        self.choice_a_id = self.tokenizer.convert_tokens_to_ids("A")
        self.choice_b_id = self.tokenizer.convert_tokens_to_ids("B")
    
    def pairwise_comparison(self, prompt: str) -> str:
        # prepare the model input
        messages = [
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        model_inputs = self.tokenizer(
            [f"{text}{self.config.reranker_answer_template}"], 
            return_tensors="pt"
        ).to(self.model.device)
        
        # constrained decoding on options
        with torch.no_grad():
            outputs = self.model(**model_inputs)
        
        # get the logits of the next token
        next_token_logits = outputs.logits[:, -1, :]
        
        # return choice "A" or "B"
        if next_token_logits[:, self.choice_a_id] > next_token_logits[:, self.choice_b_id]:
            return "A"
        else:
            return "B"

if __name__ == "__main__":
    # create the output directory
    output_dir = "results/r3/reranker"
    os.makedirs(output_dir, exist_ok=True)
    
    # prepare the data module
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    explanations = load_json(f"results/r3/rewriter/predictions.json")
    cosine_similarity_scores = load_json(f"results/r3/retriever/predictions.json")
    
    # initialize the reranker
    reranker = Reranker(config)
    
    # compare each candidate pairwisely
    ablation_options = ["r3", "r3_no_rewriter", "reranker_no_rewriter"]
    times = {ablation_option: {} for ablation_option in ablation_options}
    predictions = {ablation_option: {} for ablation_option in ablation_options}
    data_splits = {
        "train": data_module.balanced_train_indices,
        "val": data_module.balanced_val_indices,
        "test": data_module.balanced_test_indices,
    }
    
    for key, indices in data_splits.items():
        # get the dataset
        dataset = data_module.get_dataset(indices)
        
        # process each ablation option
        for ablation_option in ablation_options:
            
            # record the time to process the dataset
            start_time = time.time()
            for i in trange(len(dataset), desc=f"Processing {key} split under {ablation_option}"):
                
                # get the initial logits from retrieval stage and the corresponding prompt template
                if ablation_option == "r3":
                    logits = torch.tensor(cosine_similarity_scores["r3_no_reranker"][dataset[i]["index"]][:config.num_classes])
                    reranker_prompt_template = config.reranker_prompt_template["explanation"]
                elif ablation_option == "r3_no_rewriter":
                    logits = torch.tensor(cosine_similarity_scores["retriever_no_rewriter"][dataset[i]["index"]][:config.num_classes])
                    reranker_prompt_template = config.reranker_prompt_template["code"]
                elif ablation_option == "reranker_no_rewriter":
                    logits = torch.tensor(cosine_similarity_scores["r3_no_reranker"][dataset[i]["index"]][:config.num_classes])
                    reranker_prompt_template = config.reranker_prompt_template["code"]
                
                # get the top-k (num_candidates) candidate cwe types from the cosine_similarity_scores
                y_pred = torch.argsort(logits, descending=True, stable=True)[:config.num_candidates]
                y_prob = logits[y_pred]
                cwe_types = [data_module.cwe_info[i] for i in y_pred.tolist()] # retrieve corresponding cwe info for each candidate
                scores = {i: 0 for i in y_pred.tolist()} # initialize scores for each candidate
                
                # pairwise comparison
                for j in range(config.num_candidates):
                    for k in range(j+1, config.num_candidates):
                        # compare cwe type j with cwe type k
                        choice = reranker.pairwise_comparison(
                            prompt=reranker_prompt_template.format(
                                explanation=explanations[dataset[i]["index"]],
                                func=dataset[i]["func"],
                                patch=dataset[i]["patch"],
                                cwe_1=f"{cwe_types[j]["id"]}: {cwe_types[j]["name"]}",
                                cwe_2=f"{cwe_types[k]["id"]}: {cwe_types[k]["name"]}",
                            )
                        )
                        
                        # update the scores
                        scores[y_pred[j if choice == "A" else k].item()] += 1
                        
                        # free up the memory
                        torch.cuda.empty_cache()
                
                # rerank the y_pred and y_prob based on the scores
                # if the score is the same, keep the original order
                sorted_indices = sorted(
                    range(config.num_candidates),
                    key=lambda idx: (-scores[y_pred[idx].item()], idx) # negative for descending order
                )
                y_pred_reranked = y_pred[sorted_indices].tolist()
                y_prob_reranked = y_prob[sorted_indices].tolist()
                predictions[ablation_option][dataset[i]["index"]] = {"y_pred": y_pred_reranked, "y_prob": y_prob_reranked, "scores": scores}
            
            # record the time taken
            end_time = time.time()
            times[ablation_option][key] = end_time - start_time
    
    # save the results
    save_json(f"{output_dir}/times.json", times)
    save_json(f"{output_dir}/predictions.json", predictions)
