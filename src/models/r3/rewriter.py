import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time
from tqdm import trange

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.r3.config import R3Config
from src.data_module import PrimeVulDataModule
from src.utils.json_utils import save_json

class Rewriter():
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
    
    def generate_explanation(self, prompt: str) -> str:
        # prepare the model input
        messages = [
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        # generate the explanation
        torch.manual_seed(self.config.seed)
        generated_ids = self.model.generate(
            **model_inputs,
            generation_config=self.model.generation_config,
            max_new_tokens=self.config.max_new_tokens,
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")

if __name__ == "__main__":
    # create the output directory
    output_dir = "results/r3/rewriter/"
    os.makedirs(output_dir, exist_ok=True)
    
    # prepare the data module
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    
    # load the rewriter
    rewriter = Rewriter(config)
    
    # initialize the results containers
    times = {}
    predictions = {}
    data_splits = {
        "train": data_module.balanced_train_indices,
        "val": data_module.balanced_val_indices,
        "test": data_module.balanced_test_indices,
    }
    
    # generate explanations for each split
    for key, indices in data_splits.items():
        # get the dataset
        dataset = data_module.get_dataset(indices)
        
        # record the time to process the dataset
        start_time = time.time()
        for i in trange(len(dataset), desc=f"Processing {key} split"):
            
            # generate the explanation
            explanation = rewriter.generate_explanation(
                prompt=config.rewriter_prompt_template.format(
                    func=dataset[i]["func"],
                    patch=dataset[i]["patch"],
                )
            )
            
            # save the explanations
            predictions[dataset[i]["index"]] = explanation
            
            # free the memory
            torch.cuda.empty_cache()
        
        # record the time taken
        end_time = time.time()
        times[key] = end_time - start_time
    
    # save the results
    save_json(f"{output_dir}/times.json", times)
    save_json(f"{output_dir}/predictions.json", predictions)
