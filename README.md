# HCL-VLA: Hierarchical Continual Learning for Vision-Language-Action Models

This repository implements a continual learning pipeline for VLA (Vision-Language-Action) models on the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. The method learns a sequence of tasks without forgetting by combining task-specific LoRA fine-tuning, model fusion via task arithmetic, and a lightweight gating network trained with replay.

## Installation

```bash
# Create and activate conda environment
conda create -n hclvla python=3.10.16 -y
conda activate hclvla

# Install PyTorch
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0

# Install necessary packages
pip install packaging ninja
ninja --version; echo $?  # Should return exit code "0"
pip install "flash-attn==2.5.5" --no-build-isolation
pip install git+https://github.com/moojink/dlimp_openvla

# Install LIBERO
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e .
pip install -r experiments/robot/libero/libero_requirements.txt
cd ..

# Install FusionBench
cd fusion_bench
pip install -e .
cd ..
```

---

## Pretrained Model Setup

Download the pretrained VLM (Prism-Qwen2.5-0.5B with DINO+SigLIP) and place it under `pretrained_models/`:

```
pretrained_models/
├── Pretrained-VLM/          # Full pretrained checkpoint (safetensors + config)
├── prism-qwen25-extra-dinosiglip-224px-0_5b/   # VLM path used during training
└── configs/                 # Tokenizer and processor configs
```

---

## Dataset Preparation

Download LIBERO datasets and split them per-task. The expected structure under `data/` is:

```
data/
└── libero_split/
    ├── libero_spatial/
    │   ├── libero_spatial_no_noops_task0/
    │   ├── libero_spatial_no_noops_task1/
    │   └── ...
    ├── libero_goal/
    ├── libero_object/
    └── libero_10/
```

Use `experiments/robot/libero/regenerate_libero_dataset.py` to regenerate per-task splits from the raw LIBERO data if needed.

---

## Running the Full Pipeline

All configuration is set at the top of `main.py`. Edit the following before running:

```python
ROOT    = "/path/to/HCL-VLA"   # absolute path to this repository
DATASET = "spatial"             # spatial / goal / object / 10
END_TASK = 9                    # last task index (0-indexed)
```

Key hyperparameters:

| Variable | Description |
|---|---|
| `MAX_STEPS` | Total gradient steps for fine-tuning each task |
| `LORA_RANK` | Rank of the LoRA adapters used during fine-tuning |
| `BATCH_SIZE` | Per-GPU batch size during fine-tuning |
| `GRAD_ACCUMULATION_STEPS` | Number of steps to accumulate gradients before an optimizer update |
| `LEARNING_RATE` | Learning rate for fine-tuning |
| `ALGO_VLM` | Fusion algorithm applied to VLM backbone weights |
| `ALGO_OTHER` | Fusion algorithm applied to non-VLM weights (action head, etc.) |
| `PER_TASK_STEPS` | Gating network training steps allocated per task |
| `S_LEARNING_RATE` | Learning rate for the gating network |
| `S_BATCH_SIZE` | Batch size during gating network training |
| `S_GRAD_ACCUMULATION_STEPS` | Gradient accumulation steps during gating network training |
| `REPLAY_RATIO` | Fraction of each batch drawn from replay data of previous tasks |
| `OLD_TASK_SAMPLE_WEIGHT` | Sampling weight for each old task — controls how often each previous task's data is drawn during replay |
| `CURRENT_TASK_WEIGHT_ALPHA` | Sampling weight multiplier for the current task, computed as `alpha × number_of_old_tasks` — gives the current task proportionally more sampling opportunities relative to each individual old task |

Then run:

```bash
cd /path/to/HCL-VLA
python main.py
```

This sequentially executes Phase 1 → Phase 2 → Phase 3 → Evaluation for each task.

---

## Evaluation Only

To evaluate a fusion checkpoint on LIBERO:

```bash
python experiments/robot/libero/run_libero_eval_replay.py \
    --pretrained_checkpoint  /path/to/merge_output/merge_N_spatial \
    --pretrained_vlm_checkpoint  pretrained_models/Pretrained-VLM \
    --task_suite_name  libero_spatial \
    --eval_tasks  task0,task1,task2 \
    --num_trials_per_task  50 \
    --load_moe  True \
    --k_gate  8 \
    --nonzero_layer_keys_path  /path/to/HCL-VLA/different_keys_spatial.pt \
    --action_head_layer_num  2
```

---

## Project Structure

```
HCL-VLA/
├── main.py                          # Full pipeline entry point
├── finetune.py                      # Phase 1: task-0 fine-tuning
├── finetune_continual.py            # Phase 1: continual fine-tuning (task 1+)
├── train_replay.py                  # Phase 3: gating network training with replay
├── model_merge/
│   ├── merge_first.py               # Fuse task0 + task1 (first fusion)
│   ├── merge_merge.py               # Incremental fusion (task N into existing model)
│   ├── run_merge_first.py           # CLI wrapper for merge_first
│   └── run_merge_incremental.py     # CLI wrapper for incremental fusion
├── experiments/robot/
│   ├── openvla_utils.py             # Model loading utilities (action head, processor, etc.)
│   ├── robot_utils.py               # General robot/model utilities
│   └── libero/
│       ├── run_libero_eval.py       # Evaluation (sequential models)
│       ├── run_libero_eval_replay.py # Evaluation (fusion checkpoints after replay training)
│       ├── libero_utils.py          # LIBERO environment helpers
│       └── regenerate_libero_dataset.py
├── prismatic/                       # VLM backbone (Prismatic / OpenVLA)
├── pretrained_models/               # Pretrained checkpoints and configs
└── data/                            # LIBERO datasets (per-task splits)
```

---

## Citation

If you find this code useful, please cite our work.
