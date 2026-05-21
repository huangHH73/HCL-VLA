# HCL-VLA: Hierarchical Continual Learning for Vision-Language-Action Models

This repository implements a continual learning pipeline for VLA (Vision-Language-Action) models on the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. The method learns a sequence of tasks without forgetting by combining task-specific LoRA fine-tuning, model merging via task arithmetic, and a lightweight gating network trained with replay.

## Pipeline Overview

The full pipeline runs three phases per new task:

```
Task 0          Task 1                Task 2                ...
finetune ──┐   finetune ──┐          finetune ──┐
           │              │                      │
           └──► merge ────┴──► merge ────────────┴──► merge ──► ...
                    │                    │
                    └── train gating S ──┘
                    └── eval
```

1. **Phase 1 – LoRA Fine-tuning** (`finetune.py` / `finetune_continual.py`): Fine-tune the VLM backbone and action head on each task independently using LoRA. Task 0 starts from the pretrained model; subsequent tasks resume from the previous task's checkpoint.

2. **Phase 2 – Model Merging** (`model_merge/`): Merge task-specific LoRA weights into a shared Mixture-of-Experts (MoE) model using [FusionBench](https://github.com/tanganke/fusion_bench) algorithms (TALL-Mask, Task Arithmetic, TIES, etc.).

3. **Phase 3 – Gating Network Training** (`train_replay.py`): Freeze the merged model and train a continuous gating network *S* that routes inputs to the correct expert using task prototypes and experience replay across all seen tasks.

---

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

| Variable | Default | Description |
|---|---|---|
| `MAX_STEPS` | 5005 | Training steps per task (Phase 1) |
| `LORA_RANK` | 64 | LoRA rank for fine-tuning |
| `BATCH_SIZE` | 4 | Batch size (Phase 1) |
| `LEARNING_RATE` | 1e-4 | Learning rate (Phase 1) |
| `ALGO_VLM` | `"hclvlm"` | VLM merging algorithm |
| `ALGO_OTHER` | `"weighted_average"` | Action head / other merging algorithm |
| `K_GATE` | 8 | Top-K gate sparsity |
| `PER_TASK_STEPS` | 500 | Gating network training steps per task (Phase 3) |
| `S_LEARNING_RATE` | 2e-4 | Learning rate for gating network (Phase 3) |
| `REPLAY_RATIO` | 0.2 | Fraction of replay data per batch (Phase 3) |

Then run:

```bash
cd /path/to/HCL-VLA
python main.py
```

This sequentially executes Phase 1 → Phase 2 → Phase 3 → Evaluation for each task.

---

## Evaluation Only

To evaluate a merged checkpoint on LIBERO:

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
│   ├── merge_first.py               # Merge task0 + task1 (first merge)
│   ├── merge_merge.py               # Incremental merge (task N into existing MoE)
│   ├── run_merge_first.py           # CLI wrapper for merge_first
│   └── run_merge_incremental.py     # CLI wrapper for incremental merge
├── experiments/robot/
│   ├── openvla_utils.py             # Model loading utilities (action head, processor, etc.)
│   ├── robot_utils.py               # General robot/model utilities
│   └── libero/
│       ├── run_libero_eval.py       # Evaluation (sequential models)
│       ├── run_libero_eval_replay.py # Evaluation (merged MoE models)
│       ├── libero_utils.py          # LIBERO environment helpers
│       └── regenerate_libero_dataset.py
├── prismatic/                       # VLM backbone (Prismatic / OpenVLA)
├── pretrained_models/               # Pretrained checkpoints and configs
└── data/                            # LIBERO datasets (per-task splits)
```

---

## Citation

If you find this code useful, please cite our work.
