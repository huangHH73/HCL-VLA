"""
finetune.py

Fine-tunes Qwen2.5-0.5B via LoRA.
"""

import os
import time
from collections import deque, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type
import torch.nn.functional as F
import shutil
import draccus
import torch
import torch.distributed as dist
import torch.nn as nn
import tqdm
from accelerate import PartialState
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast
import wandb

from experiments.robot.openvla_utils import (
    check_model_logic_mismatch,
    model_is_on_hf_hub,
    update_auto_map
)
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.action_heads import L1RegressionActionHead, L1RegressionMoEActionHead
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
from prismatic.models.projectors import ProprioProjector
from prismatic.training.train_utils import (
    compute_actions_l1_loss,
    compute_token_accuracy,
    get_current_action_mask,
    get_next_actions_mask
)
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    NUM_ACTIONS_CHUNK,
    PROPRIO_DIM,
    NUM_TOKENS
)
from prismatic.vla.datasets import RLDSDataset, RLDSBatchTransform
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics
from prismatic.models import load, load_vla



# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

@dataclass
class FinetuneConfig:
    # fmt: off
    config_file_path: str = "openvla/openvla-7b"     # Path to necessary config files of LA-Adapter
    vlm_path: str = "openvla/openvla-7b"             # Path to OpenVLA model (on HuggingFace Hub or stored locally)
    use_minivlm: bool = False                        # Whether to use the prompt of Qwen
    resum_vla_path: str = "openvla/openvla-7b"       # Path to OpenVLA model (on HuggingFace Hub or stored locally)
    resume_from_replay: bool = False                 # Initialize from previous merged checkpoint after Replay/S
    replay_merged_checkpoint: str = ""               # Previous merge_N_* checkpoint containing delta/S/MoE
    replay_source_task: str = ""                     # Previous task whose evaluation-time weights initialize this task
    pretrained_vlm_checkpoint: str = ""              # Base VLM used by base + gate * delta
    nonzero_layer_keys_path: str = ""                # Parameter tensors controlled by S
    action_head_layer_num: int = 2                   # Number of task-specific Action Head blocks
    k_gate: int = 8                                  # Stored MoE router rank
    gate_hidden_dim: int = 512                       # Hidden dimension of the saved S network
    gate_clip_value: float = 1.0                     # Output scale used by the saved S network

    # Dataset
    data_root_dir: Path = Path("datasets/rlds")      # Directory containing RLDS datasets
    dataset_name: str = "aloha_scoop_x_into_bowl"    # Name of fine-tuning dataset (e.g., `aloha_scoop_x_into_bowl`)
    run_root_dir: Path = Path("runs")                # Path to directory to store logs & checkpoints
    shuffle_buffer_size: int = 100_000               # Dataloader shuffle buffer size (can reduce if OOM errors occur)

    # Algorithm and architecture
    use_l1_regression: bool = True                   # If True, trains continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, trains continuous action head with diffusion modeling objective (DDIM)
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 1                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = False                        # If True, includes robot proprioceptive state in input
    phase1_path: str = "None"

    # Training configuration
    batch_size: int = 8                              # Batch size per device (total batch size = batch_size * num GPUs)
    learning_rate: float = 5e-4                      # Learning rate
    lr_warmup_steps: int = 0.1                       # Number of steps to warm up learning rate (from 10% to 100%)
    num_steps_before_decay: int = 100000             # Number of steps before LR decays by 10x
    grad_accumulation_steps: int = 1                 # Number of gradient accumulation steps
    max_steps: int = 200000                          # Max number of training steps
    use_val_set: bool = False                        # If True, uses validation set and log validation metrics
    val_freq: int = 10_000                           # (When `use_val_set==True`) Validation set logging frequency in steps
    val_time_limit: int = 180                        # (When `use_val_set==True`) Time limit for computing validation metrics
    save_freq: int = 10_000                          # Checkpoint saving frequency in steps
    save_latest_checkpoint_only: bool = False        # If True, saves only 1 checkpoint, overwriting latest checkpoint
    #   (If False, saves all checkpoints)
    resume: bool = False                             # If True, resumes from checkpoint
    resume_step: Optional[int] = None                # (When `resume==True`) Step number that we are resuming from
    image_aug: bool = True                           # If True, trains with image augmentations (HIGHLY RECOMMENDED)
    diffusion_sample_freq: int = 50                  # (When `use_diffusion==True`) Frequency for sampling in steps

    # LoRA
    use_lora: bool = False                           # If True, uses LoRA fine-tuning
    lora_rank: int = 32                              # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                        # Dropout applied to LoRA weights
    merge_lora_during_training: bool = False         # If True, merges LoRA weights and saves result during training
    # Note: Merging can be very slow on some machines. If so, set to
    #       False and merge final checkpoint offline!

    # Full Finetune
    use_fz: bool = False                             # If True, uses LoRA fine-tuning

    # Logging
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    run_id_override: Optional[str] = None            # Optional string to override the run ID with
    wandb_log_freq: int = 10                         # WandB logging frequency in steps

    # revision version
    phase: str = "Training"
    # fmt: on
    task_id: int = 0



def remove_ddp_in_checkpoint(state_dict) -> dict:
    """
    Removes the 'module.' prefix from parameter names in a PyTorch model state dictionary that was saved using
    DistributedDataParallel (DDP).

    When a model is trained using PyTorch's DistributedDataParallel, the saved state dictionary contains parameters
    prefixed with 'module.'. This function removes these prefixes to make the state dictionary compatible when
    loading into models that are not yet wrapped in DDP.

    Args:
        state_dict (dict): PyTorch model state dictionary.

    Returns:
        dict: A new state dictionary with the same contents but with 'module.' prefixes removed from parameter names.
              Parameters without the 'module.' prefix remain unchanged.
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if k[:7] == "module.":
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


class ReplaySGatingNet(nn.Module):
    """S network architecture used by train_replay.py and replay evaluation."""

    def __init__(self, input_dim, num_gates, hidden_dim=512, clip_value=1.0, input_mode_id=1):
        super().__init__()
        self.clip_value = clip_value
        self.register_buffer("_input_mode_id", torch.tensor(input_mode_id, dtype=torch.long))
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_gates),
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return (torch.tanh(self.net(x)) * self.clip_value).squeeze(0)


def load_replay_selected_keys(path: str) -> List[str]:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Replay selected-key file not found: {path}")
    keys = torch.load(path, map_location="cpu")
    if not isinstance(keys, list):
        raise TypeError(f"Expected List[str] in {path}, got {type(keys)}")
    return [k for k in keys if isinstance(k, str)]


def load_replay_embedding_bank(cfg: FinetuneConfig):
    bank_path = Path(cfg.replay_merged_checkpoint) / "expert_text_embeddings.pt"
    task2idx_path = Path(cfg.replay_merged_checkpoint) / "task2idx.pt"
    if not bank_path.exists():
        raise FileNotFoundError(f"Expert text embedding bank not found: {bank_path}")
    if not task2idx_path.exists():
        raise FileNotFoundError(f"task2idx.pt not found: {task2idx_path}")

    payload = torch.load(bank_path, map_location="cpu")
    task2idx = torch.load(task2idx_path, map_location="cpu")
    embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
    tasks_by_index = payload.get("tasks_by_index") if isinstance(payload, dict) else None
    saved_task2idx = payload.get("task2idx") if isinstance(payload, dict) else None

    expected_task2idx = {name: int(idx) for name, idx in task2idx.items()}
    if saved_task2idx != expected_task2idx:
        raise ValueError(
            f"Embedding-bank task mapping differs from task2idx.pt: "
            f"bank={saved_task2idx}, task2idx={expected_task2idx}"
        )
    if not torch.is_tensor(embeddings) or tuple(embeddings.shape) != (len(task2idx), 896):
        shape = tuple(embeddings.shape) if torch.is_tensor(embeddings) else None
        raise ValueError(f"Expected expert embeddings of shape {(len(task2idx), 896)}, got {shape}")
    if not isinstance(tasks_by_index, list) or len(tasks_by_index) != len(task2idx):
        raise ValueError("Invalid tasks_by_index in expert_text_embeddings.pt")
    if cfg.replay_source_task not in expected_task2idx:
        raise KeyError(
            f"Replay source task {cfg.replay_source_task!r} not found; "
            f"available={list(expected_task2idx)}"
        )

    source_idx = expected_task2idx[cfg.replay_source_task]
    source_embedding = embeddings[source_idx].float().view(-1)
    similarities = F.cosine_similarity(
        embeddings.float(),
        source_embedding.unsqueeze(0).expand_as(embeddings),
        dim=1,
        eps=1e-8,
    )
    selected_expert_idx = int(similarities.argmax().item())
    selected_expert_task = tasks_by_index[selected_expert_idx]
    similarity_log = {
        task_name: float(similarities[idx].item())
        for idx, task_name in enumerate(tasks_by_index)
    }
    print(f"[Replay Resume] source task: {cfg.replay_source_task}")
    print(f"[Replay Resume] expert text similarities: {similarity_log}")
    print(
        f"[Replay Resume] selected expert: idx={selected_expert_idx}, "
        f"task={selected_expert_task}"
    )
    return source_embedding, selected_expert_idx, expected_task2idx


def build_replay_gate_key_map(base_sd, delta_sd, selected_keys):
    selected_set = set(selected_keys)
    gate_keys = []
    for key, value in delta_sd.items():
        if key == "action_queries.weight":
            continue
        if key not in base_sd or not torch.is_floating_point(value):
            continue
        if key not in selected_set:
            continue
        gate_keys.append(key)
    gate_keys = sorted(gate_keys)
    missing = sorted(selected_set - set(gate_keys))
    if missing:
        print(f"[Replay Resume] warning: {len(missing)} selected keys are unavailable; first={missing[:10]}")
    return gate_keys, {key: idx for idx, key in enumerate(gate_keys)}


def load_vla_backbone_from_replay(cfg: FinetuneConfig, device):
    """Materialize the exact evaluation-style VLM: base + S(text) * merged delta."""
    print(f"[Replay Resume] loading base VLM: {cfg.pretrained_vlm_checkpoint}")
    base_vla = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_vlm_checkpoint,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        trust_remote_code=False,
    )
    print(f"[Replay Resume] loading merged delta: {cfg.replay_merged_checkpoint}")
    delta_vla = AutoModelForVision2Seq.from_pretrained(
        cfg.replay_merged_checkpoint,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        trust_remote_code=False,
    )

    base_sd = base_vla.state_dict()
    delta_sd = delta_vla.state_dict()
    selected_keys = load_replay_selected_keys(cfg.nonzero_layer_keys_path)
    gate_keys, key2idx = build_replay_gate_key_map(base_sd, delta_sd, selected_keys)

    source_embedding, selected_expert_idx, _ = load_replay_embedding_bank(cfg)
    s_net = ReplaySGatingNet(
        input_dim=896,
        num_gates=len(gate_keys),
        hidden_dim=cfg.gate_hidden_dim,
        clip_value=cfg.gate_clip_value,
        input_mode_id=1,
    )
    s_path = Path(cfg.replay_merged_checkpoint) / "s_net.pt"
    if not s_path.exists():
        raise FileNotFoundError(f"Replay S network not found: {s_path}")
    s_state = torch.load(s_path, map_location="cpu")
    s_net.load_state_dict(s_state)
    s_net.eval()
    with torch.no_grad():
        gates = s_net(source_embedding)

    final_sd = OrderedDict()
    for key in set(base_sd.keys()) | set(delta_sd.keys()):
        if key == "action_queries.weight" and key in delta_sd:
            final_sd[key] = base_sd[key] + delta_sd[key] if key in base_sd else delta_sd[key]
            continue

        if key in delta_sd and key in key2idx and torch.is_floating_point(delta_sd[key]):
            gate = gates[key2idx[key]].to(delta_sd[key].dtype)
            final_sd[key] = base_sd[key] + gate * delta_sd[key] if key in base_sd else gate * delta_sd[key]
            continue

        if key in base_sd and key in delta_sd:
            final_sd[key] = (
                base_sd[key] + delta_sd[key]
                if torch.is_floating_point(delta_sd[key])
                else delta_sd[key]
            )
        elif key in base_sd:
            final_sd[key] = base_sd[key]
        else:
            final_sd[key] = delta_sd[key]

    missing, unexpected = base_vla.load_state_dict(final_sd, strict=False)
    if missing or unexpected:
        print(f"[Replay Resume] VLM missing keys: {missing}")
        print(f"[Replay Resume] VLM unexpected keys: {unexpected}")
    del delta_vla, delta_sd, final_sd
    return base_vla.to(device), selected_expert_idx


def collapse_replay_moe_action_head(cfg: FinetuneConfig, llm_dim: int):
    """Convert shared MoE blocks plus the text-selected expert into a regular Action Head."""
    _, selected_expert_idx, task2idx = load_replay_embedding_bank(cfg)
    moe_head = L1RegressionMoEActionHead(
        input_dim=llm_dim,
        hidden_dim=llm_dim,
        action_dim=ACTION_DIM,
        num_experts=len(task2idx),
        k_gate=cfg.k_gate,
        action_head_layer_num=cfg.action_head_layer_num,
    ).to("cpu", dtype=torch.bfloat16)
    moe_path = Path(cfg.replay_merged_checkpoint) / "action_head--checkpoint.pt"
    if not moe_path.exists():
        raise FileNotFoundError(f"Replay MoE Action Head not found: {moe_path}")
    moe_sd = remove_ddp_in_checkpoint(torch.load(moe_path, map_location="cpu"))
    moe_head.load_state_dict(moe_sd)

    single_head = L1RegressionActionHead(
        input_dim=llm_dim,
        hidden_dim=llm_dim,
        action_dim=ACTION_DIM,
    ).to("cpu", dtype=torch.bfloat16)
    single_sd = single_head.state_dict()
    share_layer_num = 24 - cfg.action_head_layer_num

    for key in list(single_sd.keys()):
        source_key = None
        source_value = None

        prefix = "model.mlp_resnet_blocks."
        if key.startswith(prefix):
            parts = key.split(".")
            block_idx = int(parts[2])
            if block_idx < share_layer_num:
                source_key = key
            else:
                local_idx = block_idx - share_layer_num
                suffix_parts = parts[3:]
                moe_prefix = f"model.mlp_resnet_moe_blocks.{local_idx}"
                if suffix_parts == ["gating_factor"]:
                    gate_key = f"{moe_prefix}.gating_factor"
                    if gate_key in moe_sd:
                        source_value = moe_sd[gate_key][selected_expert_idx].reshape(single_sd[key].shape)
                elif suffix_parts[0] == "ffn":
                    source_key = ".".join(
                        [moe_prefix, "ffn", suffix_parts[1], "experts", str(selected_expert_idx)]
                        + suffix_parts[2:]
                    )
                else:
                    source_key = ".".join(
                        [moe_prefix, suffix_parts[0], "experts", str(selected_expert_idx)]
                        + suffix_parts[1:]
                    )
        elif key.startswith("model.layer_norm2."):
            suffix = key[len("model.layer_norm2."):]
            source_key = f"model.layer_norm2.experts.{selected_expert_idx}.{suffix}"
        elif key.startswith("model.fc2."):
            suffix = key[len("model.fc2."):]
            source_key = f"model.fc2.experts.{selected_expert_idx}.{suffix}"
        elif key in moe_sd:
            source_key = key

        if source_value is None and source_key is not None and source_key in moe_sd:
            source_value = moe_sd[source_key]
        if source_value is None:
            raise KeyError(f"Could not map regular Action Head key {key!r} into replay MoE checkpoint")
        if source_value.shape != single_sd[key].shape:
            raise ValueError(
                f"Shape mismatch for {key}: source={tuple(source_value.shape)}, "
                f"target={tuple(single_sd[key].shape)}"
            )
        single_sd[key] = source_value.clone().to(single_sd[key].dtype)

    single_head.load_state_dict(single_sd)
    print(f"[Replay Resume] collapsed MoE Action Head using expert {selected_expert_idx}")
    return single_head.state_dict()



def get_run_id(cfg) -> str:
    """
    Generates or retrieves an identifier string for an experiment run.

    Args:
        cfg (FinetuneConfig): Training configuration.

    Returns:
        str: Experiment run ID.
    """
    if cfg.run_id_override is not None:
        # Override the run ID with the user-provided ID
        run_id = cfg.run_id_override
    elif cfg.resume:
        prev_run = cfg.resum_vla_path.rstrip("/").split("/")[-1]
        if "chkpt" in prev_run.split("--")[-1]:
            prev_run = "--".join(prev_run.split("--")[:-1])
        run_id = f"{prev_run}--resume-on-{cfg.dataset_name}"

    else:
        run_id = (
            f"{cfg.config_file_path.split('/')[-1]}+{cfg.dataset_name}"
            f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
            f"+lr-{cfg.learning_rate}"
        )
        if cfg.use_fz:
            run_id += f"+frozen+dropout-{cfg.lora_dropout}"
        if cfg.use_lora:
            run_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
        if cfg.image_aug:
            run_id += "--image_aug"
        if cfg.run_id_note is not None:
            run_id += f"--{cfg.run_id_note}"
    return run_id



def load_checkpoint(module_name: str, path: str, step: int, device: str = "cpu") -> dict:
    """
    Loads a checkpoint for a given module.

    Args:
        module_name (str): Name of model component to load checkpoint for.
        path (str): Path to checkpoint directory.
        step (int): Gradient step number of saved checkpoint.
        device (str): String specifying how to remap storage locations (default = "cpu").

    Returns:
        dict: PyTorch model state dictionary.
    """
    checkpoint_path = os.path.join(path, f"{module_name}--{step}_checkpoint.pt")
    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, weights_only=True, map_location=device)
    return remove_ddp_in_checkpoint(state_dict)



def wrap_ddp(module: nn.Module, device_id: int, find_unused: bool = False) -> DDP:
    """
    Wrap a module with DistributedDataParallel.

    Args:
        module (nn.Module): PyTorch module.
        device_id (str): Device ID.
        find_unused (bool): Whether to detect parameters without gradients in distributed training.

    Returns:
        DistributedDataParallel: PyTorch module wrapped with DDP.
    """
    return DDP(module, device_ids=[device_id], find_unused_parameters=find_unused, gradient_as_bucket_view=True)



def count_parameters(module: nn.Module, name: str) -> None:
    """
    Counts and prints the number of trainable parameters in a module.

    Args:
        module (nn.Module): PyTorch module.
        module_name (str): Name of model component.

    Returns:
        None.
    """
    num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)

    print(f"# trainable params in {name}: {num_params}")



def init_module(
        module_class: Type[nn.Module],
        module_name: str,
        cfg: FinetuneConfig,
        device_id: int,
        module_args: dict,
        to_bf16: bool = False,
        find_unused_params: bool = False,
) -> DDP:
    """
    Initializes a module, optionally loads checkpoint, moves to device, and wraps with DDP.

    Args:
        module_class (Type[nn.Module]): Class of PyTorch module to initialize.
        module_name (str): Name of model component to load checkpoint for.
        cfg (FinetuneConfig): Training configuration.
        device_id (str): Device ID.
        module_args (dict): Args for initializing the module.
        to_bf16 (bool): Whether to convert to torch.bfloat16 data type.
        find_unused_params (bool): Whether to detect parameters without gradients in distributed training.

    Returns:
        DistributedDataParallel: PyTorch module wrapped with DDP.
    """
    module = module_class(**module_args)
    count_parameters(module, module_name)

    if cfg.resume_from_replay:
        if module_name == "action_head":
            state_dict = collapse_replay_moe_action_head(cfg, module_args["llm_dim"])
        elif module_name == "proprio_projector":
            checkpoint_path = Path(cfg.replay_merged_checkpoint) / "proprio_projector--checkpoint.pt"
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Replay proprio projector not found: {checkpoint_path}")
            state_dict = remove_ddp_in_checkpoint(torch.load(checkpoint_path, map_location="cpu"))
        else:
            raise ValueError(f"Unsupported replay-resume module: {module_name}")
        module.load_state_dict(state_dict)
        print(f"[Replay Resume] loaded {module_name}")
    elif cfg.resume:
        state_dict = load_checkpoint(module_name, cfg.resum_vla_path, cfg.resume_step)
        module.load_state_dict(state_dict)
        print('loaded!!!!!!!!!')

    if to_bf16:
        module = module.to(torch.bfloat16)
    module = module.to(device_id)

    return wrap_ddp(module, device_id, find_unused_params)

def load_vla_backbone_for_resume(cfg: FinetuneConfig, device_id: int):
    """
    Load resumed VLA backbone from previous task checkpoint directory.
    This reads cfg.resum_vla_path/model.safetensors (or equivalent HF weights).
    """
    print(f"Loading resumed VLA backbone from: {cfg.resum_vla_path}")
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.resum_vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        trust_remote_code=False,
    ).to(device_id)
    return vla



def run_forward_pass(
        vla,
        action_head,
        proprio_projector,
        batch,
        action_tokenizer,
        device_id,
        use_l1_regression,
        use_proprio,
        use_film,
        num_patches,
        compute_diffusion_l1=False,
        cfg=None
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute model forward pass and metrics for both training and validation.

    Args:
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        action_head (nn.Module): Action head module.
        noisy_action_projector (nn.Module): Noisy action projector module (only used for diffusion).
        proprio_projector (nn.Module): Proprioceptive state projector module.
        batch (dict): Input batch.
        action_tokenizer (ActionTokenizer): Action tokenizer.
        device_id (str): Device ID.
        use_l1_regression (bool): Whether to use L1 regression.
        use_diffusion (bool): Whether to use diffusion.
        use_proprio (bool): Whether to use proprioceptive state as input.
        use_film (bool): Whether to use FiLM for better language following.
        num_patches (int): Number of vision patches.
        compute_diffusion_l1 (bool): Whether to sample actions and compute L1 loss for diffusion (do this once every
                                    diffusion_sample_freq steps during training; do it every batch for validation)

    Returns:
        tuple: (loss, metrics_dict)
            loss: The loss tensor with gradient for backpropagation.
            metrics_dict: Dictionary of computed metrics (detached values for logging).
    """
    metrics = {}

    # Get ground-truth action labels
    ground_truth_actions = batch["actions"].to(device_id).to(torch.bfloat16)
    noise, noisy_actions, diffusion_timestep_embeddings = None, None, None

    # VLA forward pass
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output: CausalLMOutputWithPast = vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
            labels=batch["labels"],
            output_hidden_states=True,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
            noisy_actions=None,
            noisy_action_projector=None,
            diffusion_timestep_embeddings=None,
            use_film=use_film,
        )

    # Get action masks needed for logging
    ground_truth_token_ids = batch["labels"][:,1:].to(device_id)
    current_action_mask = get_current_action_mask(ground_truth_token_ids)
    next_actions_mask = get_next_actions_mask(ground_truth_token_ids)

    # Compute metrics for discrete action representation (next-token prediction)
    if not (use_l1_regression):
        loss = output.loss
        predicted_token_ids = output.logits[:, num_patches:-1].argmax(dim=2)

        curr_action_accuracy = compute_token_accuracy(
            predicted_token_ids,
            ground_truth_token_ids,
            mask=current_action_mask
        )
        curr_action_l1_loss = compute_actions_l1_loss(
            action_tokenizer,
            predicted_token_ids,
            ground_truth_token_ids,
            mask=current_action_mask
        )
        next_actions_accuracy = compute_token_accuracy(
            predicted_token_ids,
            ground_truth_token_ids,
            mask=next_actions_mask
        )
        next_actions_l1_loss = compute_actions_l1_loss(
            action_tokenizer,
            predicted_token_ids,
            ground_truth_token_ids,
            mask=next_actions_mask
        )

        metrics.update(
            {
                "loss_value": loss.item(),  # Detached value for logging
                "curr_action_accuracy": curr_action_accuracy.item(),
                "curr_action_l1_loss": curr_action_l1_loss.item(),
                "next_actions_accuracy": next_actions_accuracy.item(),
                "next_actions_l1_loss": next_actions_l1_loss.item(),
            }
        )

    # Compute metrics for continuous action representations (L1 regression)
    else:
        # Get last layer hidden states
        multi_layer_hidden_states = []

        for item in output.hidden_states[0:]:
            # last_hidden_states = output.hidden_states[-1]  # (B, seq_len, D)
            # Get hidden states for text portion of prompt+response (after the vision patches)
            text_hidden_states = item[:, num_patches:-1]
            # Get hidden states for action portion of response
            batch_size = batch["input_ids"].shape[0]
            # actions_hidden_states = text_hidden_states[:, -1, :].reshape(batch_size, 1, -1).to(torch.bfloat16)
            actions_hidden_states = text_hidden_states[current_action_mask | next_actions_mask].reshape(batch_size, 1,NUM_TOKENS, -1).to(torch.bfloat16)
            task_latten_states = item[:, :num_patches].reshape(batch_size, 1, num_patches , -1)
            all_hidden_states = torch.cat((task_latten_states, actions_hidden_states),2)
            multi_layer_hidden_states.append(all_hidden_states)
        multi_layer_hidden_states = torch.cat(multi_layer_hidden_states, dim = 1)

        predicted_actions = action_head.module.predict_action(
            multi_layer_hidden_states,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
            phase=cfg.phase,
        )

        loss = torch.nn.L1Loss()(predicted_actions, ground_truth_actions)

        metrics.update(
            {
                "loss_value": loss.item(),  # Detached value for logging
            }
        )

        # Get detailed L1 losses for logging
        should_log_l1_loss = use_l1_regression
        if should_log_l1_loss:
            ground_truth_curr_action = ground_truth_actions[:, 0]
            predicted_curr_action = predicted_actions[:, 0]
            ground_truth_next_actions = ground_truth_actions[:, 1:]
            predicted_next_actions = predicted_actions[:, 1:]
            curr_action_l1_loss = torch.nn.L1Loss()(ground_truth_curr_action, predicted_curr_action)
            next_actions_l1_loss = torch.nn.L1Loss()(ground_truth_next_actions, predicted_next_actions)
            if compute_diffusion_l1:
                print('curr: ',curr_action_l1_loss.item())
                # print('next: ',next_actions_l1_loss.item())

            metrics.update(
                {
                    "curr_action_l1_loss": curr_action_l1_loss.item(),
                    "next_actions_l1_loss": next_actions_l1_loss.item(),
                }
            )

    # Return both the loss tensor (with gradients) and the metrics dictionary (with detached values)
    return loss, metrics



def compute_smoothened_metrics(metrics_deques) -> dict:
    """
    Compute smoothened metrics from recent deques.

    Args:
        metrics_deques (dict): Dictionary of deques containing recent metrics.

    Returns:
        dict: Dictionary of smoothened metrics.
    """
    smoothened_metrics = {}
    for name, deque in metrics_deques.items():
        if deque and len(deque) > 0:
            smoothened_metrics[name] = sum(deque) / len(deque)
    return smoothened_metrics



def log_metrics_to_wandb(metrics, prefix, step, wandb_entity) -> None:
    """
    Log metrics to Weights & Biases.

    Args:
        metrics (dict): Dictionary of metrics to log
        prefix (str): Prefix for metric names
        step (int): Training step
        wandb_entity (str): W&B entity instance

    Returns:
        None.
    """
    log_dict = {}
    for name, value in metrics.items():
        # Map loss_value to Loss for better readability in W&B
        if name == "loss_value":
            log_dict[f"{prefix}/Loss"] = value
        # Keep other metrics as is
        else:
            log_dict[f"{prefix}/{name.replace('_', ' ').title()}"] = value
    wandb_entity.log(log_dict, step=step)



def copy_required_python_files(target_dir: Path) -> None:
    """
    Copy required python source files into checkpoint directory.
    """
    files_to_copy = [
        "/prismatic/extern/hf/modeling_prismatic.py",
        "/prismatic/extern/hf/configuration_prismatic.py",
    ]

    os.makedirs(target_dir, exist_ok=True)

    for src in files_to_copy:
        if os.path.exists(src):
            dst = Path(target_dir) / os.path.basename(src)
            shutil.copy2(src, dst)
            print(f"Copied {src} -> {dst}")
        else:
            print(f"Warning: file not found, skip copy: {src}")


def save_training_checkpoint(
        cfg,
        run_dir,
        log_step,
        vla,
        processor,
        proprio_projector,
        noisy_action_projector,
        action_head,
        train_dataset,
        distributed_state,
        new_state_dict,
) -> None:
    """
    Save checkpoint for continual training.

    Saved items:
    - checkpoint_dir/model.safetensors       : merged backbone for next task resume
    - checkpoint_dir/lora_adapter/           : current task LoRA adapter
    - checkpoint_dir/action_head--step.pt
    - checkpoint_dir/proprio_projector--step.pt
    - processor / dataset statistics / code files
    """
    if cfg.save_latest_checkpoint_only:
        checkpoint_dir = run_dir
        checkpoint_name_suffix = "latest_checkpoint.pt"
    else:
        checkpoint_dir = Path(str(run_dir) + f"--{log_step}_chkpt")
        checkpoint_name_suffix = f"{log_step}_checkpoint.pt"

    adapter_dir = checkpoint_dir / "lora_adapter"

    if distributed_state.is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
        if cfg.use_lora:
            os.makedirs(adapter_dir, exist_ok=True)

        update_auto_map(str(checkpoint_dir))
        copy_required_python_files(checkpoint_dir)
        save_dataset_statistics(train_dataset.dataset_statistics, checkpoint_dir)
        print(f"Saving Model Checkpoint for Step {log_step}")

    dist.barrier()

    if distributed_state.is_main_process:
        # Save processor/tokenizer metadata
        processor.save_pretrained(checkpoint_dir)

        # Save current task LoRA adapter separately
        if cfg.use_fz:
            vla.module.save_pretrained(checkpoint_dir)
        elif cfg.use_lora:
            vla.module.save_pretrained(adapter_dir)

        # Save other trainable modules
        if proprio_projector is not None:
            torch.save(
                proprio_projector.state_dict(),
                checkpoint_dir / f"proprio_projector--{checkpoint_name_suffix}"
            )

        if action_head is not None:
            torch.save(
                action_head.state_dict(),
                checkpoint_dir / f"action_head--{checkpoint_name_suffix}"
            )

    dist.barrier()

    # Save merged model.safetensors for next-task resume
    if cfg.use_lora and cfg.merge_lora_during_training:
        if cfg.resume_from_replay:
            # Rebuild the same evaluation-style initialization, then merge the
            # current task LoRA into it for the next task's checkpoint.
            base_vla, _ = load_vla_backbone_from_replay(cfg, "cpu")
        elif cfg.resume:
            # Resume case: current backbone already comes from previous task checkpoint
            base_vla = AutoModelForVision2Seq.from_pretrained(
                cfg.resum_vla_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=False,
                trust_remote_code=False,
            )
        else:
            if cfg.use_minivlm:
                config = AutoConfig.from_pretrained("pretrained_models/configs/config.json")
                base_vla = AutoModelForVision2Seq.from_config(
                    config,
                    torch_dtype=torch.bfloat16
                )

                merge_state_dict = dict(new_state_dict)
                merge_state_dict["action_queries.weight"] = vla.state_dict()[
                    "module.base_model.model.action_queries.weight"
                ].cpu()

                missing_keys, unexpected_keys = base_vla.load_state_dict(merge_state_dict, strict=False)
                print("Load base state for merge:")
                print("Missing keys:", missing_keys)
                print("Unexpected keys:", unexpected_keys)
            else:
                base_vla = AutoModelForVision2Seq.from_pretrained(
                    cfg.config_file_path,
                    torch_dtype=torch.bfloat16,
                    low_cpu_mem_usage=False,
                    trust_remote_code=False,
                )

        merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir)
        merged_vla = merged_vla.merge_and_unload()

        if distributed_state.is_main_process:
            merged_vla.save_pretrained(checkpoint_dir)
            update_auto_map(str(checkpoint_dir))
            print(f"Saved merged model for Step {log_step} at: {checkpoint_dir}")

        dist.barrier()



def run_validation(
        vla,
        action_head,
        noisy_action_projector,
        proprio_projector,
        val_dataloader,
        action_tokenizer,
        device_id,
        cfg,
        num_patches,
        log_step,
        distributed_state,
        val_time_limit,
) -> None:
    """
    Compute validation set metrics for logging.

    Args:
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        action_head (nn.Module): Action head module.
        noisy_action_projector (nn.Module): Noisy action projector module (only used for diffusion).
        proprio_projector (nn.Module): Proprioceptive state projector module.
        val_dataloader (DataLoader): Validation data loader.
        action_tokenizer (ActionTokenizer): Action tokenizer.
        device_id (str): Device ID.
        cfg (FinetuneConfig): Training configuration.
        num_patches (int): Number of vision patches.
        log_step (int): Current logging step.
        distributed_state (PartialState): Distributed training state.
        val_time_limit (int): Time limit for computing validation metrics.

    Returns:
        None.
    """
    val_start_time = time.time()
    vla.eval()
    val_batches_count = 0

    # List to store validation metrics
    all_val_metrics = []

    with torch.no_grad():
        for batch in val_dataloader:
            # Always compute L1 loss for validation, even for diffusion
            _, metrics = run_forward_pass(
                vla=vla,
                action_head=action_head,
                proprio_projector=proprio_projector,
                batch=batch,
                action_tokenizer=action_tokenizer,
                device_id=device_id,
                use_l1_regression=cfg.use_l1_regression,
                use_proprio=cfg.use_proprio,
                use_film=cfg.use_film,
                num_patches=num_patches,
                compute_diffusion_l1=True,
            )

            # Add the loss value to the metrics
            metrics["loss"] = metrics["loss_value"]
            all_val_metrics.append(metrics)
            val_batches_count += 1

            # Cut testing on validation set short if it exceeds time limit
            if time.time() - val_start_time > val_time_limit:
                break

    # Compute average validation metrics
    avg_val_metrics = {}
    for metric_name in all_val_metrics[0].keys():
        values = [metrics[metric_name] for metrics in all_val_metrics if metric_name in metrics]
        if values:
            avg_val_metrics[metric_name] = sum(values) / len(values)

    # Add batch count to metrics
    avg_val_metrics["val_batches_count"] = val_batches_count

    # Log validation metrics to W&B
    if distributed_state.is_main_process:
        log_metrics_to_wandb(avg_val_metrics, "VLA Val", log_step, wandb)



@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    """
    Fine-tunes base VLA on demonstration dataset via LoRA.

    Allows toggling different action representations (discrete vs. continuous), different learning objectives
    (next-token prediction vs. L1 regression vs. diffusion), FiLM. Also allows for additional model inputs,
    such as additional camera images and robot proprioceptive state. Assumes parallel action generation with
    action chunking.

    Args:
        cfg (FinetuneConfig): Training configuration.

    Returns:
        None.
    """

    global RAW_STATE_DICT

    assert not (cfg.use_l1_regression and cfg.use_diffusion), (
        "Cannot do both L1 regression and diffusion. Please pick one of them!"
    )

    # Trim trailing forward slash ('/') in VLA path if it exists
    cfg.config_file_path = cfg.config_file_path.rstrip("/")
    print(f"Fine-tuning OpenVLA Model `{cfg.config_file_path}` on `{cfg.dataset_name}`")

    # Get experiment run ID
    run_id = get_run_id(cfg)
    run_dir = cfg.run_root_dir / f"task{cfg.task_id}"
    os.makedirs(run_dir, exist_ok=True)

    # GPU setup
    distributed_state = PartialState()
    device_id = distributed_state.local_process_index
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    # Initialize wandb logging
    if distributed_state.is_main_process:
        wandb.init(project=cfg.wandb_project, name=f"ft+{run_id}", mode="offline")

    # Print detected constants
    print(
        "Detected constants:\n"
        f"\tNUM_ACTIONS_CHUNK: {NUM_ACTIONS_CHUNK}\n"
        f"\tACTION_DIM: {ACTION_DIM}\n"
        f"\tPROPRIO_DIM: {PROPRIO_DIM}\n"
        f"\tACTION_PROPRIO_NORMALIZATION_TYPE: {ACTION_PROPRIO_NORMALIZATION_TYPE}"
    )

    # Two options:
    # (1) Base model is on Hugging Face Hub
    #   - Then download it and record the path to the download directory
    # (2) Base model is stored locally
    #   - Then register model config in HF Auto Classes
    # In both cases, we want to check whether any changes have been made to
    # the `modeling_prismatic.py` file in this codebase; if so, we will copy
    # the file to the downloaded or locally stored checkpoint directory so
    # that the user's changes to the VLA class logic go into effect

    if model_is_on_hf_hub(cfg.config_file_path):
        # Download model directly from Hugging Face Hub
        vla_download_path = snapshot_download(repo_id=cfg.config_file_path)
        # Overwrite VLA path
        cfg.config_file_path = vla_download_path
    else:
        # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)


    # Update config.json and sync model files
    if distributed_state.is_main_process:
        update_auto_map(cfg.config_file_path)
        check_model_logic_mismatch(cfg.config_file_path)

    # Wait for model files to be synced
    # dist.barrier()

    # Load processor and VLA
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    if cfg.resume_from_replay:
        processor_source = cfg.replay_merged_checkpoint
    else:
        processor_source = cfg.resum_vla_path if cfg.resume else cfg.config_file_path
    processor = AutoProcessor.from_pretrained(processor_source, trust_remote_code=True)

    # ---------------------------------------------------------
    # Build VLA backbone
    # Fresh task: initialize from pretrained source
    # Resume task: load merged model.safetensors from previous task
    # ---------------------------------------------------------
    if cfg.resume_from_replay:
        vla, selected_replay_expert_idx = load_vla_backbone_from_replay(cfg, device_id)
        print(f"[Replay Resume] VLA initialized with expert index {selected_replay_expert_idx}")
        RAW_STATE_DICT = {}
    elif cfg.resume:
        vla = load_vla_backbone_for_resume(cfg, device_id)
        RAW_STATE_DICT = {}
    else:
        if cfg.use_minivlm:
            hf_token = ''
            if 'prism-qwen25-extra-dinosiglip-224px-0_5b' in cfg.vlm_path:
                vlm = load(cfg.vlm_path, hf_token=hf_token, load_for_training=True)
            else:
                vlm = load_vla(
                    cfg.vlm_path,
                    hf_token=hf_token,
                    load_for_training=True,
                )

            config = AutoConfig.from_pretrained("pretrained_models/configs/config.json")
            vla = AutoModelForVision2Seq.from_config(
                config,
                torch_dtype=torch.bfloat16
            ).to(device_id)

            replace_map = [
                ("vision_backbone.dino_featurizer", "vision_backbone.featurizer"),
                ("vision_backbone.siglip_featurizer", "vision_backbone.fused_featurizer"),
                ("llm_backbone.llm", "language_model"),
                ("projector.projector.0", "projector.fc1"),
                ("projector.projector.2", "projector.fc2"),
                ("projector.projector.4", "projector.fc3"),
                ("gamma", "scale_factor"),
            ]

            def rename_state_dict_keys(state_dict, replace_map):
                new_state_dict = {}
                for k, v in state_dict.items():
                    new_k = k
                    for old, new in replace_map:
                        if old in new_k:
                            new_k = new_k.replace(old, new)
                    new_state_dict[new_k] = v
                return new_state_dict

            old_state_dict = vlm.state_dict()
            RAW_STATE_DICT = rename_state_dict_keys(old_state_dict, replace_map)

            missing_keys, unexpected_keys = vla.load_state_dict(RAW_STATE_DICT, strict=False)
            print("Initial load from pretrained backbone:")
            print("Missing keys:", missing_keys)
            print("Unexpected keys:", unexpected_keys)

            del old_state_dict
        else:
            RAW_STATE_DICT = {}
            vla = AutoModelForVision2Seq.from_pretrained(
                cfg.config_file_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=False,
                trust_remote_code=False,
            ).to(device_id)

    # Set number of images in VLA input
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)

    # ---------------------------------------------------------
    # LoRA behavior
    # Resume task: DO NOT load old lora_adapter
    #              create a new LoRA with the same config
    # Fresh task : same behavior
    # ---------------------------------------------------------
    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=2 * cfg.lora_rank,
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)

        # Keep action_queries trainable
        for name, param in vla.named_parameters():
            if "action_queries" in name:
                param.requires_grad = True

        vla.print_trainable_parameters()

    else:
        for name, param in vla.named_parameters():
            if "action_queries" in name:
                param.requires_grad = True



    # FiLM setup
    if cfg.use_film:
        count_parameters(vla.vision_backbone, "vla.vision_backbone (original)")
        # Wrap vision backbone with FiLM wrapper
        # Important: For this, must specify `vla.model.vision_backbone` instead of just `vla.vision_backbone`, since the
        # latter would cause the new wrapped backbone to be saved as a new attribute of `vla` instead of overwriting the
        # original one (due to the LoRA wrapper)
        vla.model.vision_backbone = FiLMedPrismaticVisionBackbone(
            vision_backbone=vla.model.vision_backbone,
            llm_dim=vla.llm_dim,
        )
        count_parameters(vla.vision_backbone, "vla.vision_backbone (post-wrap)")

        vla.model.vision_backbone = vla.model.vision_backbone.to(device_id)

    # Wrap VLA with DDP
    vla = wrap_ddp(vla, device_id, find_unused=True)
    proprio_projector = None
    action_head = None

    # If applicable, instantiate proprio projector
    if cfg.use_proprio:
        proprio_projector = init_module(
            ProprioProjector,
            "proprio_projector",
            cfg,
            device_id,
            {"llm_dim": vla.module.llm_dim, "proprio_dim": PROPRIO_DIM},
            to_bf16=True,
        )

    # If applicable, instantiate continuous action head for L1 regression
    if cfg.use_l1_regression:
        action_head = init_module(
            L1RegressionActionHead,
            "action_head",
            cfg,
            device_id,
            {
                "input_dim": vla.module.llm_dim,
                "hidden_dim": vla.module.llm_dim,
                "action_dim": ACTION_DIM,
            },
            to_bf16=True,
        )

    # Get number of vision patches
    NUM_PATCHES = vla.module.vision_backbone.get_num_patches() * vla.module.vision_backbone.get_num_images_in_input()
    # If we have proprio inputs, a single proprio embedding is appended to the end of the vision patch embeddings

    # Instantiate optimizer
    trainable_params = [param for param in vla.parameters() if param.requires_grad]

    if cfg.use_l1_regression:
        trainable_params += [param for param in action_head.parameters() if param.requires_grad]

    if cfg.use_proprio:
        trainable_params += [param for param in proprio_projector.parameters() if param.requires_grad]

    print(f"# total trainable params: {sum(p.numel() for p in trainable_params)}")
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Record original learning rate
    original_lr = optimizer.param_groups[0]["lr"]

    # Create learning rate scheduler
    # 1. MultiStepLR
    scheduler = MultiStepLR(
        optimizer,
        milestones=[cfg.num_steps_before_decay],  # Number of steps after which LR will change
        gamma=0.1,  # Multiplicative factor of learning rate decay
    )
    # 2. CosineAnnealingLR
    # scheduler = CosineAnnealingLR(
    #         optimizer,
    #         T_max=cfg.num_steps_before_decay,
    #         eta_min=0.0001,
    #         )

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # train_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder,
    # )
    # ---

    # We assume that the model takes as input one third-person camera image and 1 or 2 optional wrist camera image(s)
    use_wrist_image = cfg.num_images_in_input > 1

    # Create training and optional validation datasets
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=use_wrist_image,
        use_minivlm=cfg.use_minivlm
    )
    train_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=tuple(vla.module.config.image_sizes),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
    )
    if cfg.use_val_set:
        val_dataset = RLDSDataset(
            cfg.data_root_dir,
            cfg.dataset_name,
            batch_transform,
            resize_resolution=tuple(vla.module.config.image_sizes),
            shuffle_buffer_size=cfg.shuffle_buffer_size // 10,
            image_aug=cfg.image_aug,
            train=False,
        )

    # [Important] Save dataset statistics so that we can unnormalize actions during inference
    if distributed_state.is_main_process:
        save_dataset_statistics(train_dataset.dataset_statistics, run_dir)

    # Create collator and dataloader
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important: Set to 0 if using RLDS, which uses its own parallelism
    )
    #print('Len of dataloader: ', len(dataloader))
    if cfg.use_val_set:
        val_batch_size = cfg.batch_size
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            sampler=None,
            collate_fn=collator,
            num_workers=0,  # Important: Set to 0 if using RLDS, which uses its own parallelism
        )

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_metrics = {
        "loss_value": deque(maxlen=cfg.grad_accumulation_steps),
        "curr_action_accuracy": deque(maxlen=cfg.grad_accumulation_steps),
        "curr_action_l1_loss": deque(maxlen=cfg.grad_accumulation_steps),
        "next_actions_accuracy": deque(maxlen=cfg.grad_accumulation_steps),
        "next_actions_l1_loss": deque(maxlen=cfg.grad_accumulation_steps),
    }

    # Start training
    local_step = 0
    saved_steps = set()

    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        vla.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            # Compute training metrics and loss
            compute_diffusion_l1 = (
                    (cfg.use_l1_regression and batch_idx % cfg.diffusion_sample_freq == 0)
                    or (cfg.use_diffusion and batch_idx % cfg.diffusion_sample_freq == 0)
            )

            loss, metrics = run_forward_pass(
                vla=vla,
                action_head=action_head,
                proprio_projector=proprio_projector if cfg.use_proprio else None,
                batch=batch,
                action_tokenizer=action_tokenizer,
                device_id=device_id,
                use_l1_regression=cfg.use_l1_regression,
                use_proprio=cfg.use_proprio,
                use_film=cfg.use_film,
                num_patches=NUM_PATCHES,
                compute_diffusion_l1=compute_diffusion_l1,
                cfg=cfg,
            )

            # Normalize loss to account for gradient accumulation
            normalized_loss = loss / cfg.grad_accumulation_steps

            # Backward pass
            normalized_loss.backward()

            # Store recent train metrics
            for metric_name, value in metrics.items():
                if metric_name in recent_metrics:
                    recent_metrics[metric_name].append(value)

            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                # [If applicable] Linearly warm up learning rate from 10% to 100% of original
                if cfg.lr_warmup_steps > 0:
                    lr_progress = min((local_step + 1) / cfg.lr_warmup_steps, 1.0)
                    current_lr = original_lr * (0.1 + 0.9 * lr_progress)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = current_lr

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                local_step += 1
                progress.update(1)

                # Compute smoothened train metrics
                smoothened_metrics = compute_smoothened_metrics(recent_metrics)

                # Push Metrics to W&B
                if distributed_state.is_main_process and local_step % cfg.wandb_log_freq == 0:
                    log_metrics_to_wandb(smoothened_metrics, "VLA Train", local_step, wandb)
                    wandb.log(
                        {
                            "VLA Train/Learning Rate": optimizer.param_groups[0]["lr"],
                        },
                        step=local_step,
                    )

                # Save model checkpoint
                if (
                        local_step > 0
                        and local_step % cfg.save_freq == 0
                        and local_step not in saved_steps
                ):
                    save_training_checkpoint(
                        cfg=cfg,
                        run_dir=run_dir,
                        log_step=local_step,
                        vla=vla,
                        processor=processor,
                        proprio_projector=proprio_projector if cfg.use_proprio else None,
                        noisy_action_projector=None,
                        action_head=action_head,
                        train_dataset=train_dataset,
                        distributed_state=distributed_state,
                        new_state_dict=RAW_STATE_DICT,
                    )
                    saved_steps.add(local_step)

                # Test model on validation set
                if cfg.use_val_set and local_step > 0 and local_step % cfg.val_freq == 0:
                    run_validation(
                        vla=vla,
                        action_head=action_head,
                        noisy_action_projector=None,
                        proprio_projector=proprio_projector if cfg.use_proprio else None,
                        val_dataloader=val_dataloader,
                        action_tokenizer=action_tokenizer,
                        device_id=device_id,
                        cfg=cfg,
                        num_patches=NUM_PATCHES,
                        log_step=local_step,
                        distributed_state=distributed_state,
                        val_time_limit=cfg.val_time_limit,
                    )
                    # Set model back to training mode after validation
                    vla.train()

                # Stop training when current task max_steps is reached
                if local_step >= cfg.max_steps:
                    print(f"Max step {cfg.max_steps} reached! Stopping training...")
                    break


if __name__ == "__main__":
    finetune()
