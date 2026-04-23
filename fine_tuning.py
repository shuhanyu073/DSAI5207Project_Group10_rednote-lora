```python
import torch
import json
import os
import glob
import matplotlib.pyplot as plt
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)
from datasets import load_dataset, Dataset
from peft import LoraConfig, TaskType, get_peft_model
from typing import Dict, List, Optional, Any

# ============================================================================
# Configuration Section (Optimized for speed on 4090 24GB)
# ============================================================================
# Model - Switch to Qwen variant with better Chinese support
MODEL_NAME_OR_PATH = "/root/autodl-tmp/DeepSeek-R1-Distill-Qwen-7B"

# Data paths
TRAIN_JSON_PATH = "/root/autodl-tmp/mydata/train.json"
VAL_JSON_PATH = "/root/autodl-tmp/mydata/valid.json"

# Training hyperparameters
OUTPUT_DIR = "/root/autodl-tmp/deepseek/fine-tuning/output/deepseek_qwen"  # New output directory
PER_DEVICE_TRAIN_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 5e-4
WARMUP_STEPS = 200
MAX_GRAD_NORM = 1.0
NUM_TRAIN_EPOCHS = 10
LOGGING_STEPS = 50
EVAL_STEPS = 50
SAVE_STEPS = 50
SAVE_STRATEGY = "steps"
SAVE_TOTAL_LIMIT = 100

# Data processing
MAX_SEQ_LENGTH = 1536

# LoRA
LORA_R = 8
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Visualization
LOSS_PLOT_PATH = os.path.join(OUTPUT_DIR, "loss_curve.png")

# Resume training automatically if checkpoint exists
AUTO_RESUME = True


# ============================================================================
# End of Configuration Section
# ============================================================================


class CustomDataCollator(DataCollatorForSeq2Seq):
    def __call__(self, features: List[Dict[str, Any]]) -> Optional[Dict[str, torch.Tensor]]:
        features = [f for f in features if f is not None]
        if not features:
            return None

        for feature in features:
            for k, v in feature.items():
                if isinstance(v, list):
                    feature[k] = torch.tensor(v)

        batch = super().__call__(features)
        return batch


class SaveBestModelCallback(TrainerCallback):
    """
    Custom callback to save the best model (overwrite) after each evaluation.
    """

    def on_evaluate(self, args, state, control, **kwargs):
        if state.best_model_checkpoint is not None and state.best_metric is not None:
            best_dir = os.path.join(args.output_dir, "best_model")
            print(f"[Callback] New best model achieved! Saving to {best_dir}")
            kwargs["model"].save_pretrained(best_dir)
            kwargs["tokenizer"].save_pretrained(best_dir)


def build_conversation_prompt(example: Dict[str, Any], tokenizer: AutoTokenizer) -> str:
    """
    Use Qwen's chat_template to build conversation prompt, ensuring consistency with training format.
    If the tokenizer does not have a built-in chat_template, fallback to manually constructing ChatML format.
    """
    # Prefer using the tokenizer's built-in chat_template (recommended)
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": example.get("instruction", "")}]
        if example.get("input"):
            messages[0]["content"] += example["input"]
        # Add conversation history (if any)
        if example.get("history"):
            for user_msg, assistant_msg in example["history"]:
                messages.insert(-1, {"role": "user", "content": user_msg})
                messages.insert(-1, {"role": "assistant", "content": assistant_msg})
        # Build full conversation (including assistant reply for loss computation)
        full_messages = messages + [{"role": "assistant", "content": example["output"]}]
        prompt = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
        return prompt.strip()
    else:
        # Fallback: manually construct ChatML (Qwen natively supports it; usually not reached)
        prompt = ""
        if example.get("history"):
            for user_msg, assistant_msg in example["history"]:
                prompt += f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                prompt += f"<|im_start|>assistant\n{assistant_msg}<|im_end|>\n"
        current_input = example.get("instruction", "")
        if example.get("input"):
            current_input += example["input"]
        prompt += f"<|im_start|>user\n{current_input}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n{example['output']}<|im_end|>\n"
        return prompt.strip()


def process_func(example: Dict[str, Any], tokenizer: AutoTokenizer) -> Optional[Dict[str, List[int]]]:
    """
    Tokenize and create labels with masking for non-assistant tokens.
    Uses tokenizer's chat template for consistent formatting.
    """
    if not example.get("instruction") or not example.get("output"):
        return None

    # Build conversation messages (including assistant reply)
    messages = []
    if example.get("history"):
        for user_msg, assistant_msg in example["history"]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})

    current_input = example["instruction"]
    if example.get("input"):
        current_input += example["input"]
    messages.append({"role": "user", "content": current_input})
    messages.append({"role": "assistant", "content": example["output"]})

    # Generate prompt using chat_template (without generation prompt)
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # Tokenize
    encodings = tokenizer(
        prompt,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding=False,
        return_tensors=None,
    )

    # Build labels: compute loss only on assistant part
    # Method: locate the start of assistant marker and set tokens before it to -100
    input_ids = encodings["input_ids"]
    labels = [-100] * len(input_ids)

    # Locate the starting token index of assistant reply
    assistant_start_marker = "<|im_start|>assistant\n"
    marker_tokens = tokenizer(assistant_start_marker, add_special_tokens=False)["input_ids"]
    marker_len = len(marker_tokens)

    # Find the marker sequence in input_ids (search from the end for the last occurrence)
    response_start_idx = None
    for i in range(len(input_ids) - marker_len, -1, -1):
        if input_ids[i:i + marker_len] == marker_tokens:
            response_start_idx = i + marker_len
            break

    if response_start_idx is not None:
        labels[response_start_idx:] = input_ids[response_start_idx:]
    else:
        # If marker not found, fallback: use whole sequence for loss (not recommended but avoids filtering)
        print(f"Warning: assistant marker not found, using full sequence for loss.")
        labels = input_ids.copy()

    return {
        "input_ids": input_ids,
        "attention_mask": encodings["attention_mask"],
        "labels": labels,
    }


def load_and_process_dataset(data_path: str, tokenizer: AutoTokenizer) -> Dataset:
    """
    Load a JSON dataset file, process each example, and return a Dataset.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    print(f"Loading dataset from {data_path} ...")
    dataset = load_dataset("json", data_files=data_path)["train"]
    print(f"  Raw examples: {len(dataset)}")

    processed_examples = []
    for example in dataset:
        processed = process_func(example, tokenizer)
        if processed is not None:
            processed_examples.append(processed)

    if not processed_examples:
        print(f"⚠️ Warning: No valid examples after processing {data_path}. Please check data format and tokenizer.")
        return Dataset.from_list([])  # Return empty dataset; error will occur later with clear cause

    print(f"  Valid examples after filtering: {len(processed_examples)}")
    return Dataset.from_list(processed_examples)


def get_latest_checkpoint(output_dir: str) -> Optional[str]:
    """
    Find the latest checkpoint in output_dir.
    Priority: 'latest_checkpoint' symlink, then the largest checkpoint-* directory.
    """
    latest_symlink = os.path.join(output_dir, "latest_checkpoint")
    if os.path.exists(latest_symlink):
        print(f"  Found symlink: {latest_symlink}")
        return latest_symlink

    checkpoints = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: int(x.split("-")[-1]))
    latest = checkpoints[-1]
    print(f"  Found checkpoint directory: {latest}")
    return latest


def plot_loss_curves(trainer_state, save_path: str):
    """
    Extract loss values from trainer state and save plot.
    """
    log_history = trainer_state.log_history

    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    plt.figure(figsize=(10, 6))
    if train_steps:
        plt.plot(train_steps, train_losses, label="Training Loss", marker="o", markersize=3)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Validation Loss", marker="s", markersize=5)

    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Loss plot saved to: {save_path}")


def main():
    print("=" * 60)
    print("Starting fine-tuning script with Qwen base model")
    print("=" * 60)

    # Load tokenizer and model
    print("\n[1/5] Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME_OR_PATH,
        use_fast=False,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Qwen tokenizer natively supports ChatML; no need to manually add special tokens
    # Ensure padding_side is correct (right for training, left for generation)
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME_OR_PATH,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
    )
    print("  Model loaded successfully.\n")

    # Prepare datasets
    print("[2/5] Loading and processing datasets...")
    train_dataset = load_and_process_dataset(TRAIN_JSON_PATH, tokenizer)
    print(f"  Training samples: {len(train_dataset)}")
    eval_dataset = load_and_process_dataset(VAL_JSON_PATH, tokenizer)
    print(f"  Validation samples: {len(eval_dataset)}\n")

    # LoRA configuration
    print("[3/5] Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_MODULES,
        inference_mode=False,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
    )
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    print("  PEFT model ready.\n")

    # Training arguments
    print("[4/5] Configuring training arguments...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        max_grad_norm=MAX_GRAD_NORM,
        logging_steps=LOGGING_STEPS,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        save_strategy=SAVE_STRATEGY,
        save_steps=SAVE_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        save_on_each_node=True,
        gradient_checkpointing=True,
        bf16=True,
        fp16=False,
        remove_unused_columns=False,
        optim="adamw_torch",
        dataloader_pin_memory=True,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_steps=-1,
    )
    print("  Training arguments configured.\n")

    # Data collator
    data_collator = CustomDataCollator(
        tokenizer,
        padding=True,
        return_tensors="pt",
    )

    # Check for checkpoint to resume from
    resume_checkpoint = None
    if AUTO_RESUME and os.path.exists(OUTPUT_DIR):
        print("Checking for existing checkpoints to resume...")
        latest = get_latest_checkpoint(OUTPUT_DIR)
        if latest:
            print(f"  Resuming from checkpoint: {latest}\n")
            resume_checkpoint = latest
        else:
            print("  No checkpoint found. Starting from scratch.\n")
    else:
        print("  Auto-resume disabled or output directory missing. Starting from scratch.\n")

    # Trainer
    print("[5/5] Initializing trainer...")
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    trainer.add_callback(SaveBestModelCallback())
    print("  Trainer initialized.\n")

    # Training
    print("=" * 60)
    print("Starting training loop...")
    print("=" * 60)
    try:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
        print("\nTraining completed successfully!")
    except Exception as e:
        print(f"\nError during training: {e}")
        raise
    finally:
        print("\nSaving final model (last checkpoint)...")
        trainer.save_model()
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"Model saved to: {OUTPUT_DIR}")

        if trainer.state.log_history:
            plot_loss_curves(trainer.state, LOSS_PLOT_PATH)
        else:
            print("No training logs found; skipping loss plot.")

    print("=" * 60)
    print("Script finished.")
    print("=" * 60)


if __name__ == "__main__":
    main()
```