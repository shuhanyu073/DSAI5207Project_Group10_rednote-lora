```python
import torch
import json
import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from typing import Dict, List

# ============================================================================
# User Configuration Section
# ============================================================================
BASE_MODEL_PATH = "/root/autodl-tmp/DeepSeek-R1-Distill-Qwen-7B"

MODELS = {
    "Base": "/root/autodl-tmp/DeepSeek-R1-Distill-Qwen-7B",
    "Best": "/root/autodl-tmp/deepseek/fine-tuning/output/deepseek_qwen/checkpoint-500",
    "Last": "/root/autodl-tmp/deepseek/fine-tuning/output/deepseek_qwen/checkpoint-2600",
    # Add more models here
}

TEST_JSON_PATH = "/root/autodl-tmp/mydata/test.json"
OUTPUT_DIR = "/root/autodl-tmp/deepseek/fine-tuning/evaluation_qwen"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_SEQ_LENGTH = 1536
BATCH_SIZE = 1

# ============================================================================
# Internal Implementation
# ============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def is_lora_adapter(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def load_model_and_tokenizer(model_path: str):
    print(f"\nLoading tokenizer from {BASE_MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model from {BASE_MODEL_PATH}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        device_map="auto",
        dtype=torch.bfloat16,
    )

    if is_lora_adapter(model_path):
        print(f"Loading LoRA adapter from {model_path}...")
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        print(f"Loading full model from {model_path}...")
        if model_path == BASE_MODEL_PATH:
            model = base_model
        else:
            del base_model
            gc.collect()
            torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                dtype=torch.bfloat16,
            )

    model.eval()
    return model, tokenizer


def compute_loss(model, tokenizer, prompt: str) -> float:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LENGTH).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    assistant_start_marker = "<|im_start|>assistant\n"
    marker_tokens = tokenizer(assistant_start_marker, add_special_tokens=False)["input_ids"]
    marker_len = len(marker_tokens)
    response_start_idx = None
    for i in range(input_ids.size(1) - marker_len, -1, -1):
        if torch.equal(input_ids[0, i:i + marker_len], torch.tensor(marker_tokens, device=device)):
            response_start_idx = i + marker_len
            break

    labels = input_ids.clone()
    if response_start_idx is not None:
        labels[0, :response_start_idx] = -100

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss.item()
    return loss


def build_conversation_prompt(example: Dict, tokenizer: AutoTokenizer) -> str:  # Fix: added tokenizer parameter
    messages = []
    if example.get("history"):
        for user_msg, assistant_msg in example["history"]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})
    current_input = example.get("instruction", "")
    if example.get("input"):
        current_input += example["input"]
    messages.append({"role": "user", "content": current_input})
    messages.append({"role": "assistant", "content": example["output"]})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def load_test_data(file_path: str) -> List[Dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError("Test JSON should be a list of examples.")
    return data


def evaluate_model(model, tokenizer, test_data: List[Dict], model_name: str) -> List[float]:
    losses = []
    for example in tqdm(test_data, desc=f"Evaluating {model_name}"):
        prompt = build_conversation_prompt(example, tokenizer)  # Fix: pass tokenizer argument
        loss = compute_loss(model, tokenizer, prompt)
        losses.append(loss)
    return losses


def main():
    print(f"Loading test data from {TEST_JSON_PATH}...")
    test_data = load_test_data(TEST_JSON_PATH)
    print(f"Test samples: {len(test_data)}")

    results = {}
    all_losses = {}

    for name, path in MODELS.items():
        print(f"\n{'=' * 50}")
        print(f"Evaluating model: {name} ({path})")
        model, tokenizer = load_model_and_tokenizer(path)
        losses = evaluate_model(model, tokenizer, test_data, name)
        all_losses[name] = losses
        avg_loss = np.mean(losses)
        std_loss = np.std(losses)
        results[name] = {"avg": avg_loss, "std": std_loss}
        print(f"{name} -> Avg Loss: {avg_loss:.4f} ± {std_loss:.4f}")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(all_losses)
    df.index.name = "sample_index"
    csv_path = os.path.join(OUTPUT_DIR, "test_losses.csv")
    df.to_csv(csv_path)
    print(f"\nDetailed losses saved to: {csv_path}")

    print("\n=== Summary ===")
    summary_df = pd.DataFrame(results).T
    print(summary_df)

    plt.figure(figsize=(8, 6))
    data_to_plot = [all_losses[name] for name in MODELS.keys()]
    plt.boxplot(data_to_plot, tick_labels=list(MODELS.keys()))
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Test Set Loss Distribution")
    plt.grid(True, alpha=0.3)
    plot_path = os.path.join(OUTPUT_DIR, "loss_boxplot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Boxplot saved to: {plot_path}")


if __name__ == "__main__":
    main()
```