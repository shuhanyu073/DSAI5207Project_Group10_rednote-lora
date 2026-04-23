# LoRA Fine-Tuning of LLMs for Xiaohongshu Marketing Copy Generation

**A lightweight adaptation of large language models to the writing style of Xiaohongshu (Little Red Book) using Low-Rank Adaptation (LoRA).**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](demo.ipynb)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Table of Contents
- [Overview](#overview)
- [Environment Setup](#environment-setup)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Reproducing Experimental Results](#reproducing-experimental-results)
  - [1. Small‑scale validation (Qwen2‑1.5B)](#1-small-scale-validation-qwen2-15b)
  - [2. Main experiment (DeepSeek‑R1‑Distill‑Qwen‑7B)](#2-main-experiment-deepseek-r1-distill-qwen-7b)
  - [3. Model evaluation on test set](#3-model-evaluation-on-test-set)
- [Interactive Gradio Demo](#interactive-gradio-demo)
- [Repository Structure](#repository-structure)
- [Key Findings](#key-findings)
- [References](#references)

---

## Overview

This project investigates whether **LoRA** (Hu et al., 2022) can efficiently adapt a general‑purpose large language model to generate marketing copy in the distinctive style of **Xiaohongshu** (Little Red Book), a popular Chinese social platform known for its authentic, emoji‑rich, and highly structured short posts.

Two experimental stages are included:

1. **Small‑scale validation**  
   - Model: `Qwen2‑1.5B‑Instruct`  
   - LoRA rank: 4 (target modules: *q_proj*, *v_proj*)  
   - Hardware: Google Colab Tesla T4 (16 GB VRAM)  
   - Training: 1 epoch on 8,306 samples  

2. **Main experiment**  
   - Model: `DeepSeek‑R1‑Distill‑Qwen‑7B`  
   - LoRA rank: 8 (target modules: all 7 linear layers)  
   - Hardware: NVIDIA RTX 4090 (24 GB VRAM)  
   - Training: 10 epochs with early stopping based on validation loss  

Evaluation relies on **masked cross‑entropy loss** (computed only on the assistant portion), qualitative human comparison, and a per‑sample test set analysis.

**Key result** – The best LoRA‑fine‑tuned 7B checkpoint reduces test loss by **32 %** relative to the base model while training only **0.097 %** of the full parameters.

---

## Environment Setup

The code requires **Python 3.9+** and is built on the Hugging Face ecosystem.  
The recommended installation is via `pip`:

```bash
pip install -r requirements.txt
```

A typical `requirements.txt` should list:
```
torch>=2.0.0
transformers>=4.36.0
peft>=0.7.0
datasets>=2.14.0
accelerate
gradio
jupyter
ipywidgets
matplotlib
pandas
tqdm
```
For Colab usage (demo notebook), execute these cell commands directly inside the notebook – dependencies will be installed automatically.

---

## Dataset & Preprocessing

We use the public **RedNote‑Vibe** dataset, which contains Xiaohongshu posts with user metadata.  
- **Original source**: [RedNote-Vibe on Hugging Face](https://huggingface.co/datasets/RedNoteVibe/RedNote-Vibe)  
- **Raw file**: `training_set_human.jsonl` (one JSON object per line)

**Preprocessing steps** (implemented in `preprocessing.ipynb`):
1. Filter posts with `liked_count ≥ 5` and content length between **30** and **500** characters.
2. Extract a short product/topic description from hashtags or the first 20 characters.
3. Create instruction‑output pairs:
   - `instruction`: `"Write a RedNote style marketing copy for: {product_desc}"`
   - `output`: original post content
   - `input`: empty string (no additional context)
   - `system` and `history`: empty (reserved for compatibility)
4. Shuffle and split: **train / validation / test = 8 : 1 : 1**
5. Save as `train.json`, `valid.json`, `test.json` in `processed_data/`.

**How to run**:  
- Place `training_set_human.jsonl` in the project root (or modify the `INPUT_FILE` path in the notebook).  
- Open and run `preprocessing.ipynb` – the processed files will appear under `processed_data/`.

The full pipeline keeps **10,383** high‑quality samples (retention rate ≈ 20 %).

---

## Reproducing Experimental Results

### 1. Small‑scale validation (Qwen2‑1.5B)

Open the notebook **`demo.ipynb`** in Google Colab (GPU runtime, e.g. T4).  
The notebook contains four cells:

- **Cell 1** loads `train.json`, `valid.json`, `test.json`, installs dependencies, initialises `Qwen2‑1.5B‑Instruct` with a **LoRA adapter** (rank 4, targeting `q_proj` and `v_proj`), and tokenises the data.
- **Cell 2** trains the LoRA model for **1 epoch** using the `Trainer` API and saves the adapter as `lora_model.zip`.
- **Cell 3** reloads the LoRA model and provides an **interactive widget** to generate marketing copy for any product.
- **Cell 4** loads the **base model (no LoRA)** as a baseline and offers an identical interactive interface for comparison.

**Expected outcome**:  
After one short epoch, the LoRA‑fine‑tuned model already produces more emoji‑rich, hashtag‑laden content than the base model, while training fewer than 0.1 % of the parameters.

> **Note**: The notebook uses the Alpaca‑style prompt format (`### Instruction:\n...\n\n### Response:\n`). This is kept separate from the main experiment to demonstrate a lightweight workflow.

### 2. Main experiment (DeepSeek‑R1‑Distill‑Qwen‑7B)

The core training script is **`fine_tuning.py`**.  
It uses the **Qwen chat template** (ChatML) and implements masked loss calculation for the assistant part.

**Steps**:

1. **Prepare data** – ensure `train.json` and `valid.json` exist (generated by `preprocessing.ipynb`).
2. **Modify paths** in `fine_tuning.py` – set the following variables according to your system:
   - `MODEL_NAME_OR_PATH` – path to `DeepSeek-R1-Distill-Qwen-7B`.
   - `TRAIN_JSON_PATH`, `VAL_JSON_PATH` – paths to the processed data.
   - `OUTPUT_DIR` – directory where checkpoints and logs will be saved.
3. **Launch training**:
   ```bash
   python fine_tuning.py
   ```
   The script automatically resumes from the latest checkpoint if the output directory already exists (`AUTO_RESUME = True`).

**Training configuration highlights**:
- LoRA: `r=8`, `α=32`, `dropout=0.05`, target modules – `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`.
- Batch size: 4 × 8 gradient accumulation = effective batch of 32.
- Maximum sequence length: **1536** tokens.
- Learning rate: `5e-4` with cosine schedule, warm‑up of 200 steps.
- Evaluation every 50 steps; model that achieves the lowest validation loss is saved as `best_model/` inside the output directory.

**Optimal checkpoint** – Based on our training logs, the checkpoint **at step 500** (`checkpoint-500`) generally yields the lowest validation loss before over‑fitting begins.  
The evaluation script uses this checkpoint by default (see Section 3).

### 3. Model evaluation on test set

The script **`test.py`** computes **per‑sample cross‑entropy loss** (masked to the assistant part) on the test set for multiple model variants.

**Supported models** (configured in the `MODELS` dictionary inside `test.py`):
- `Base`: the original, un‑fine‑tuned model (`DeepSeek-R1-Distill-Qwen-7B`).
- `Best`: the LoRA adapter at the optimal step (`checkpoint-500`).
- `Last`: the LoRA adapter at the final training step (`checkpoint-2600`).

**Steps**:
1. Update the paths (`BASE_MODEL_PATH`, `TEST_JSON_PATH`, `MODELS`) in `test.py` to match your environment.
2. Run:
   ```bash
   python test.py
   ```
3. The script outputs:
   - Average loss and standard deviation for each model.
   - A CSV file (`test_losses.csv`) with per‑sample losses.
   - A box plot (`loss_boxplot.png`) comparing loss distributions.

Example results (from our run):

| Model | Avg Loss (± std) |
|-------|------------------|
| Base  | 2.48 ± 0.62      |
| Best  | 1.68 ± 0.54      |
| Last  | 1.81 ± 0.58      |

---

## Interactive Gradio Demo

A minimal web interface built with **Gradio** allows you to generate Xiaohongshu‑style copy interactively.

**File**: `show.py`

**Setup**:
1. Modify `BASE_MODEL_PATH` and `LORA_ADAPTER_PATH` to point to your local model and the **best checkpoint** (e.g., `checkpoint-500`).
2. Install Gradio (`pip install gradio`) if not already present.
3. Run:
   ```bash
   python show.py
   ```
4. Open your browser to `http://localhost:6006`.

The interface provides:
- A text box for the product/topic prompt.
- Advanced parameter sliders (temperature, top‑p, repetition penalty).
- Pre‑filled examples to quickly test common scenarios.

---

## Repository Structure

```
project/
├── preprocessing.ipynb         # Data filtering, formatting, and splitting
├── demo.ipynb                  # Lightweight Qwen2-1.5B LoRA validation (Colab)
├── fine_tuning.py              # Full fine-tuning script for DeepSeek-7B
├── test.py                     # Test-set loss evaluation for multiple checkpoints
├── show.py                     # Gradio web demo
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── processed_data/             # Generated train/valid/test.json files
│   ├── train.json
│   ├── valid.json
│   └── test.json
└── output/                     # Saved models, logs, and plots
    ├── lora_model/             # (from demo)
    ├── deepseek_qwen/          # (from fine_tuning.py)
    │   ├── checkpoint-500/
    │   ├── checkpoint-2600/
    │   ├── best_model/
    │   └── loss_curve.png
    └── evaluation_qwen/        # (from test.py)
        ├── test_losses.csv
        └── loss_boxplot.png
```

---

## Key Findings

1. **Efficient domain transfer** – LoRA enabled the **7 B** model to capture Xiaohongshu’s style with only **0.097 %** of parameters updated, achieving a **32 % test loss reduction**.
2. **Small dataset, quick over‑fitting** – Because the dataset is limited (~8 k training samples), validation loss began to rise after approximately **500** steps (≈ 2 epochs). Regular checkpoints or the `best_model` callback are essential.
3. **Qualitative improvement** – Human evaluation shows the fine‑tuned model produces more authentic emoticons, hashtags, and platform‑specific phrasing than the base model.
4. **Reproducibility** – All training and evaluation logic is provided, with consistent random seeds and clear data splits.

---

## References

- **LoRA**: *Hu, E. J., Shen, Y., Wallis, P., Allen‑Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low‑Rank Adaptation of Large Language Models. ICLR.*  
- **Qwen2‑1.5B‑Instruct**: [https://huggingface.co/Qwen/Qwen2-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2-1.5B-Instruct)  
- **DeepSeek‑R1‑Distill‑Qwen‑7B**: [https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)  
- **RedNote‑Vibe dataset**: [https://huggingface.co/datasets/RedNoteVibe/RedNote-Vibe](https://huggingface.co/datasets/RedNoteVibe/RedNote-Vibe)

---

*This project is part of a deep learning course assignment. For questions or collaborations, please open an issue.*
```