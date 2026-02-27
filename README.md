# Query Complexity Classifier

Fine-tune Llama 3.2-1B to classify user queries by complexity level (easy/medium/hard) for intelligent routing to different LLM models.

## Project Structure

- **generate_training_data.ipynb** - Create training dataset using LLMs
- **generate_classification_data.ipynb** - Prepare processed data for model training
- **finetune_llama3.2-1B.ipynb** - Main notebook: model training, evaluation, and cost analysis
- **ollama_utils.py** - Helper functions for local model inference

## Overview

### Goal
Route queries to appropriately-sized models to balance cost and quality. Queries classified as "easy" use cheaper models (Haiku), "medium" use Sonnet, "hard" use Opus.

### Approach
- **Model**: Llama 3.2-1B with parameter-efficient fine-tuning
- **Architecture**: Freeze most layers, unfreeze last transformer blocks + classification head
- **Training**: AdamW with warmup + cosine annealing LR schedule (5 epochs)
- **Data split**: 85% train / 10% val / 5% test

### Key Findings
- Two configurations tested: conservative (1 block unfrozen) vs aggressive (4 blocks unfrozen, 25%)
- Identified class imbalance in dataset (medium/hard overrepresented)
- In the test distribution, router doesn't save costs vs always using Sonnet (due to data bias)
- Framework generalizes well to balanced distributions or topic-based routing

## Setup

```bash
# Install dependencies
pip install torch transformers huggingface_hub matplotlib seaborn scikit-learn

# Ollama (for local inference cost evaluation)
# Download from https://ollama.ai
# Run: ollama serve
# Pull model: ollama pull llama3.1:8b
```

## Running the Notebook

1. Update Hugging Face token in cell 3 (or use environment variable)
2. Run cells sequentially - each section builds on previous outputs
3. Generated artifacts: `clf_model_control_lr.pth`, confusion matrices, training curves

## Notes

- This is a portfolio learning project, not production-optimized
- Model performance can be improved with hyperparameter tuning and balanced data
- Inference cost analysis uses approximations (Llama tokenizer as proxy for Claude pricing)
- Designed for MacOS Apple Silicon but runs on CPU/CUDA with minor adjustments
