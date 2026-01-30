import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time
from tqdm import trange

import torch
from torch import Tensor
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

from src.models.r3.config import R3Config
from src.data_module import PrimeVulDataModule
from src.utils.json_utils import load_json, save_json

class Retriever():
    def __init__(self, config: R3Config):
        # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_names["retriever"],
            padding_side="left",
        )
        self.model = AutoModel.from_pretrained(
            config.model_names["retriever"],
            dtype="auto",
            device_map="auto",
        ).eval()
    
    @staticmethod
    def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1] # get the last token logits of all batch as final embeddings
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
    
    @staticmethod
    def get_detailed_instruct(task_description: str, query: str) -> str:
        return f"Instruct: {task_description}\nQuery:{query}"
    
    def get_embedding(self, text: str) -> Tensor:
        # tokenize the input texts
        model_inputs = self.tokenizer(
            text,
            truncation=False,
            return_tensors="pt",
        ).to(self.model.device)
        
        # inference
        with torch.no_grad():
            outputs = self.model(**model_inputs)
        
        # pool the last hidden states as the embedding
        embedding = self.last_token_pool(outputs.last_hidden_state, model_inputs["attention_mask"])
        
        # l2 normalization for cosine similarity calculation
        return F.normalize(embedding, p=2, dim=1)

if __name__ == "__main__":
    # create the output directory
    output_dir = "results/r3/retriever/"
    os.makedirs(output_dir, exist_ok=True)
        
    # prepare the data module
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    dataset = data_module.get_dataset(data_module.valid_cwe_indices)
    explanations = load_json(f"results/r3/rewriter/predictions.json")
    
    # initialize the retriever
    retriever = Retriever(config)
    
    # prepare cwe type embeddings based on cwe info
    cwe_type_embeddings = []
    for item in data_module.cwe_info:
        cwe_type_embeddings.append(retriever.get_embedding(f"{item["id"]}: {item["name"]}"))
        torch.cuda.empty_cache()
    cwe_type_embeddings = torch.cat(cwe_type_embeddings, dim=0)
    
    # initialize the results containers
    ablation_options = ["r3_no_reranker", "retriever_no_rewriter"]
    times = {ablation_option: {} for ablation_option in ablation_options}
    predictions = {ablation_option: {} for ablation_option in ablation_options}
    query_embeddings = {ablation_option: [] for ablation_option in ablation_options}
    data_splits = {
        "train": data_module.balanced_train_indices,
        "val": data_module.balanced_val_indices,
        "test": data_module.balanced_test_indices,
    }
    
    # calculate cosine similarity scores between each query and all cwe types
    for key, indices in data_splits.items():
        # get the dataset
        dataset = data_module.get_dataset(indices)
        
        # process each ablation option
        for ablation_option in ablation_options:
            
            # record the time to process the dataset
            start_time = time.time()
            for i in trange(len(dataset), desc=f"Processing {key} split under {ablation_option}"):
                
                # prepare the instruction and query
                if ablation_option == "r3_no_reranker":
                    query = explanations[dataset[i]["index"]]
                    instruction = config.retriever_query_instruction["explanation"]
                elif ablation_option == "retriever_no_rewriter":
                    query = f"{dataset[i]["func"]}\n{dataset[i]["patch"]}"
                    instruction = config.retriever_query_instruction["code"]
                
                # get the query embedding
                query_embedding = retriever.get_embedding(
                    retriever.get_detailed_instruct(instruction, query)
                )
                
                # save the cosine similarity scores and query embeddings
                predictions[ablation_option][dataset[i]["index"]] = (query_embedding @ cwe_type_embeddings.T).tolist()[0]
                query_embeddings[ablation_option].append(query_embedding)
                
                # free the memory
                torch.cuda.empty_cache()
            
            # record the time taken
            end_time = time.time()
            times[ablation_option][key] = end_time - start_time
    
    # save the results
    save_json(f"{output_dir}/times.json", times)
    save_json(f"{output_dir}/predictions.json", predictions)
    torch.save(
        {
            "cwe_type_embeddings": cwe_type_embeddings,
            "code_embeddings": torch.cat(query_embeddings["retriever_no_rewriter"], dim=0),
            "exp_embeddings": torch.cat(query_embeddings["r3_no_reranker"], dim=0),
        },
        f"{output_dir}/embeddings.pt", 
    )
