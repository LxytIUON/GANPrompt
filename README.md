# GANPrompt Open-Source Repository

> This repository provides the reference implementation and experimental scripts for the paper *GANPrompt: Improving LLM-Based Recommendations with GAN-Enhanced Diversity Prompts*.

- **Diversity_GAN/**: Contains code for training a T5-based *diversity encoder* (generator) and an MLP discriminator through adversarial learning.  
- **LLM_Rec/**: Includes scripts for fine-tuning recommendation models based on reconstructed/enhanced text, incorporating collaborative signals (e.g., DIN).

> Note: Some scripts currently contain hard-coded paths and incomplete configurations (e.g., local model and checkpoint paths in `LLM_Rec/config.py`). Please update these according to your local environment.

---

## Environment Requirements

- Python 3.10 or 3.11  
- NVIDIA GPU with CUDA (recommended). CPU mode is supported for limited scripts but may run slower.  
- Main dependencies are listed in **requirements.txt**:

```bash
pip install -r requirements.txt
```

---

## Preparing Data and Models

1. **Datasets**  
   The code is designed for datasets such as *Amazon-Beauty*, *Toys_and_Games*, *Sports_and_Outdoors*, and *Books*.  
   Place your cleaned `train/test/valid` CSV files in your chosen data directory and update the relevant paths in each `config.py`.

2. **Pretrained Models**  
   - The **Diversity_GAN** component uses a **T5 encoder** (`model/t5_generator.py`). Specify the model in your script (e.g., `t5-base`).  
   - The **LLM_Rec** component uses the **Llama tokenizer** and **LoRA fine-tuning** (see `LLM_Rec/main.py` and `col_model`).  
     The parameters `base_model`, `lora_checkpoint`, and `sm_checkpoint` in `LLM_Rec/config.py` currently refer to local paths.  
     You must update them to valid paths on your system or comment them out if unnecessary.

---

## Quick Start

### 1. Train the Diversity Encoder (GAN)

Navigate to the directory:
```bash
cd GANPrompt/GANPrompt/Diversity_GAN
```

Minimal example (adjust parameters and paths as needed):
```bash
python main.py \
  --model_name t5-base \
  --data_dir /path/to/your/data \
  --output_dir ./runs/gan_encoder
```

> This script uses the `transformers` T5 model and a PyTorch training loop, relying on libraries such as `pandas`, `numpy`, and `tqdm`.  
> The diversity representations generated here will be used in the subsequent LLM fine-tuning stage.

---

### 2. Fine-Tune the LLM Recommender (with Collaborative Guidance)

Navigate to:
```bash
cd ../LLM_Rec
```

Modify the following parameters in `config.py`:
- `base_model`: path to your local Llama weights or a Hugging Face model name.  
- `data`: name of the target dataset.  
- Update or comment out the hard-coded `sm_checkpoint` and `lora_checkpoint` paths.  
- Toggle optional features such as `mlp`, `lora`, and `sm_train` as needed.

Run (example command, adjust based on your setup):
```bash
python main.py \
  --data Beauty \
  --train_batch_size 2 \
  --epochs 5 \
  --log_path ./logs/beauty_run
```

---

### 3. Results and Logs

- Training logs and checkpoints will be saved in the directory specified by `log_path` or a default subdirectory.  
- For reproducibility, it is recommended to record dataset paths, model names, and hyperparameters in a YAML or JSON file and include this configuration in your README.

---

## Citation

If you use this repository or parts of the code in your research, please cite the corresponding paper:

> *GANPrompt: Improving LLM-Based Recommendations with GAN-Enhanced Diversity Prompts*  
> [Add citation details once available]

---

## License

This project is released for academic research and educational purposes.  
Please review the license file for more details.
