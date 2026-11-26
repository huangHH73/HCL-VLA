"""
train_s_replay.py

Phase 2: freeze pretrain VLM / shared delta-sum / action head / proprio,
train only the continuous gating network S.

Design:
1. shared_checkpoint_dir contains the shared delta-sum model weights
2. pretrained_vlm_checkpoint contains the base model weights
3. S outputs continuous gates to scale each tensor in the shared delta-sum
4. Forward pass is equivalent to:
      W_final = W_pretrain + gate * Δsum
5. Each batch is from a single task; steps alternate across task0~current_task
6. expert_idx for the frozen MoE action head is set from task2idx.pt
"""

import os
import re
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from itertools import islice
import draccus
import torch
import torch.nn as nn
import tqdm
from accelerate import PartialState
from torch.optim import AdamW
from torch.utils.data import DataLoader, IterableDataset
from torch.func import functional_call

from safetensors.torch import save_file, load_file
from experiments.robot.robot_utils import get_model, set_seed_everywhere
from experiments.robot.openvla_utils import (
    get_moe_action_head,
    get_proprio_projector,
    get_processor,
)
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSDataset, RLDSBatchTransform
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.training.train_utils import (
    get_current_action_mask,
    get_next_actions_mask,
)
from prismatic.vla.constants import NUM_TOKENS

os.environ["TOKENIZERS_PARALLELISM"] = "false"

EXPERT_TEXT_EMBEDDINGS_NAME = "expert_text_embeddings.pt"


# =========================
# Config
# =========================

@dataclass
class TrainSConfig:
    pretrained_vlm_checkpoint: str = ""
    shared_checkpoint_dir: str = ""
    task2idx_path: str = ""                  # shared_checkpoint_dir/task2idx.pt
    nonzero_layer_keys_path: str = ""

    config_file_path: str = "pretrained_models/configs"
    vlm_path: str = "pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b"

    data_root_dir: Path = Path("data/libero_split/libero_goal")
    task_suite_name: str = "libero_goal"
    current_task_name: str = "task8"
    replay_ratio: float = 0.1

    train_steps: int = 500
    batch_size: int = 4
    learning_rate: float = 1e-4
    grad_accumulation_steps: int = 1
    gate_hidden_dim: int = 512
    gate_clip_value: float = 2.0

    current_task_sample_weight: float = 2.0
    old_task_sample_weight: float = 1.0

    use_minivlm: bool = True
    num_images_in_input: int = 2
    use_proprio: bool = True
    use_l1_regression: bool = True
    use_film: bool = False
    phase: str = "TrainS"

    k_gate: int = 8
    action_head_layer_num: int = 3
    use_router: bool = False
    num_experts: int = 1
    expert_idx: int = 0
    expert_name: Optional[str] = None

    # ===== utils =====
    seed: int = 7
    num_workers: int = 0
    save_name: str = "s_net.pt"
    model_family: str = "mergevla"

    # ===== S input =====
    prototype_dim: int = 896
    prototype_path: str = ""
    use_task_prototype: bool = False

    train_delta_params: bool = True
    delta_learning_rate: float = 1e-5


# =========================
# S network
# =========================

class SGatingNet(nn.Module):
    """
    Takes a batch of aggregated features, outputs one gate scalar per parameter tensor.
    Output dim = len(delta_param_keys)
    """
    def __init__(
            self,
            input_dim: int,
            num_gates: int,
            hidden_dim: int = 512,
            clip_value: float = 1.0,
            input_mode_id: int = 1,
    ):
        super().__init__()
        self.clip_value = clip_value
        # Persist the S-input modality in the checkpoint. 0 = prototype, 1 = text.
        self.register_buffer("_input_mode_id", torch.tensor(input_mode_id, dtype=torch.long))
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_gates),
        )

        self._fixed_init_weights()

    def _fixed_init_weights(self):
        """Fix the random seed for S-net initialization so weights are reproducible."""
        original_seed = torch.initial_seed()
        torch.manual_seed(8888)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / (fan_in**0.5)
                    nn.init.uniform_(m.bias, -bound, bound)

        torch.manual_seed(original_seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [D] or [1, D]
        if x.dim() == 1:
            x = x.unsqueeze(0)
        gates = self.net(x)                      # [1, L]
        gates = torch.tanh(gates) * self.clip_value
        return gates.squeeze(0)                  # [L]


# =========================
# Dataset wrapper: ratio subset
# =========================

class ReplaySubsetIterableDataset(IterableDataset):
    """
    Simple ratio-based truncation wrapper for an IterableDataset.
    __iter__ yields only the first `ratio` fraction of samples.
    Approximate but acceptable since RLDSDataset has an internal shuffle buffer.
    """
    def __init__(self, base_dataset: IterableDataset, dataset_len: int, ratio: float):
        super().__init__()
        self.base_dataset = base_dataset
        self.dataset_len = dataset_len
        self.ratio = ratio
        self.max_items = max(1, int(dataset_len * ratio))

    def __iter__(self):
        return islice(iter(self.base_dataset), self.max_items)

    def __len__(self):
        return self.max_items


# =========================
# Helpers
# =========================

def build_replay_task_names(current_task_name: str) -> List[str]:
    cur_id = int(current_task_name.replace("task", ""))
    return [f"task{i}" for i in range(cur_id + 1)]



def get_task_prototype(
        prototype_dict: Dict[str, torch.Tensor],
        task_name: str,
        device: torch.device,
) -> torch.Tensor:
    if task_name not in prototype_dict:
        raise KeyError(f"{task_name} not found in prototype_dict")
    return prototype_dict[task_name].to(device)


def build_or_load_task_prototypes(
        cfg: TrainSConfig,
        task_names: List[str],
) -> Dict[str, torch.Tensor]:
    """
    Read-only: load existing prototype.pt without any modification or generation.
    Rules:
    1. Raise if file does not exist.
    2. Only load existing prototype vectors; never auto-generate new ones.
    3. Raise if any required task is missing from the file.
    4. No file write operations at any point.
    """
    if cfg.prototype_path:
        prototype_path = cfg.prototype_path
    else:
        prototype_path = os.path.join(cfg.shared_checkpoint_dir, "prototype.pt")

    prototype_dim = cfg.prototype_dim

    if not os.path.exists(prototype_path):
        raise FileNotFoundError(
            f"[ERROR] Prototype file not found: {prototype_path}\n"
            f"Auto-generation is disabled. Prepare the prototype file before running."
        )

    loaded = torch.load(prototype_path, map_location="cpu")
    if not isinstance(loaded, dict):
        raise TypeError(f"[ERROR] Prototype file must be Dict[str, Tensor], got {type(loaded)}")

    prototype_dict = {}
    for k, v in loaded.items():
        if isinstance(k, str) and torch.is_tensor(v):
            v = v.float().view(-1)
            if v.numel() != prototype_dim:
                raise ValueError(
                    f"[ERROR] Task {k} prototype dim mismatch: expected {prototype_dim}, got {v.numel()}"
                )
            prototype_dict[k] = v

    print(f"[INFO] Prototype file loaded (read-only): {prototype_path}")
    print(f"[INFO] Tasks in prototype file: {sorted(prototype_dict.keys())}")

    missing_tasks = [task for task in task_names if task not in prototype_dict]
    if len(missing_tasks) > 0:
        raise KeyError(
            f"[ERROR] Missing task prototypes: {missing_tasks}\n"
            f"Please add them to the prototype file before running."
        )

    final_dict = {task: prototype_dict[task] for task in task_names}
    print(f"[INFO] All required task prototypes validated: {sorted(final_dict.keys())}")

    return final_dict


def load_original_safetensors_keys(safetensors_path: str) -> List[str]:
    if not os.path.exists(safetensors_path):
        raise FileNotFoundError(f"Original safetensors not found: {safetensors_path}")

    raw_state = load_file(safetensors_path)
    original_keys = list(raw_state.keys())

    print(f"[INFO] Loaded original safetensors keys from: {safetensors_path}")
    print(f"[INFO] Num original keys: {len(original_keys)}")
    return original_keys

def save_delta_model_matching_original_keys(
        delta_model: nn.Module,
        original_safetensors_path: str,
        save_path: str,
        metadata: Optional[Dict[str, str]] = None,
):
    """
    Save only the keys that exist in original_safetensors_path.
    For each key, use the tensor from the trained delta_model state_dict.
    This guarantees:
      1. Saved keys exactly match the original safetensors.
      2. No extra layers attached to the model are accidentally saved.
      3. metadata={"format": "pt"} is preserved.
    """
    if metadata is None:
        metadata = {"format": "pt"}

    delta_core = get_model_core(delta_model)
    current_state = delta_core.state_dict()

    original_state = load_file(original_safetensors_path)
    original_keys = list(original_state.keys())

    filtered_state = {}
    missing_keys = []

    for k in original_keys:
        if k not in current_state:
            missing_keys.append(k)
            continue

        v = current_state[k]
        if not torch.is_tensor(v):
            raise TypeError(f"current_state[{k}] is not a tensor: {type(v)}")

        filtered_state[k] = v.detach().cpu().contiguous()

    if len(missing_keys) > 0:
        raise KeyError(
            f"{len(missing_keys)} keys exist in original safetensors but not in current model state. "
            f"First 20 missing keys: {missing_keys[:20]}"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    tmp_path = save_path + ".tmp"
    save_file(filtered_state, tmp_path, metadata=metadata)
    os.replace(tmp_path, save_path)

    print(f"[INFO] Saved filtered safetensors to: {save_path}")
    print(f"[INFO] Num tensors saved: {len(filtered_state)}")
    print(f"[INFO] Metadata: {metadata}")




def set_trainable_delta_params(
        delta_model: nn.Module,
        gate_keys: List[str],
        train_delta_params: bool = True,
) -> List[str]:
    """
    Unfreeze only the parameters in delta_model that belong to gate_keys.
    Returns the list of actually unfrozen parameter keys.
    """
    delta_core = get_model_core(delta_model)
    delta_named_params = dict(delta_core.named_parameters())
    delta_named_buffers = dict(delta_core.named_buffers())

    for p in delta_core.parameters():
        p.requires_grad = False

    trainable_param_keys = []
    skipped_nonparam_keys = []

    if not train_delta_params:
        print("[INFO] train_delta_params=False, delta_model remains frozen.")
        return trainable_param_keys

    for k in gate_keys:
        if k in delta_named_params:
            delta_named_params[k].requires_grad = True
            trainable_param_keys.append(k)
        elif k in delta_named_buffers:
            skipped_nonparam_keys.append(k)
        else:
            skipped_nonparam_keys.append(k)

    print(f"[INFO] trainable delta param keys: {len(trainable_param_keys)}")
    if len(trainable_param_keys) > 0:
        print(f"[INFO] first 20 trainable delta param keys: {trainable_param_keys[:20]}")

    if len(skipped_nonparam_keys) > 0:
        print(f"[WARN] {len(skipped_nonparam_keys)} gate keys are not trainable params.")
        print(f"[WARN] first 20 skipped keys: {skipped_nonparam_keys[:20]}")

    return trainable_param_keys



def extract_target_text_from_ids(
        ids_1d: List[int],
        tokenizer,
):
    mask, debug = build_target_sentence_mask_for_ids(
        ids_1d=ids_1d,
        tokenizer=tokenizer,
        return_debug=True,
    )

    target_indices = debug["target_token_indices"]

    if len(target_indices) == 0:
        return ""

    target_ids = [ids_1d[i] for i in target_indices]
    text = tokenizer.decode(target_ids, skip_special_tokens=False)

    text = text.strip("? \t\n")
    text = " ".join(text.split())

    return text


def load_selected_gate_keys(nonzero_layer_keys_path: str) -> List[str]:
    if not nonzero_layer_keys_path:
        raise ValueError("cfg.nonzero_layer_keys_path is empty!")

    if not os.path.exists(nonzero_layer_keys_path):
        raise FileNotFoundError(
            f"nonzero_layer_keys_path not found: {nonzero_layer_keys_path}"
        )

    selected_keys = torch.load(nonzero_layer_keys_path, map_location="cpu")

    if not isinstance(selected_keys, list):
        raise TypeError(
            f"Expected a List[str] in {nonzero_layer_keys_path}, got {type(selected_keys)}"
        )

    selected_keys = [k for k in selected_keys if isinstance(k, str)]

    print(f"[INFO] Loaded selected gate keys from: {nonzero_layer_keys_path}")
    print(f"[INFO] Num selected gate keys: {len(selected_keys)}")
    return selected_keys


def make_dataset_name(task_suite_name: str, task_name: str) -> str:
    return f"{task_suite_name}_no_noops_{task_name}"

def _find_all_subseq(haystack_ids: List[int], needle_ids: List[int]) -> List[Tuple[int, int]]:
    matches = []
    n, m = len(haystack_ids), len(needle_ids)
    if m == 0 or n < m:
        return matches
    for i in range(n - m + 1):
        if haystack_ids[i:i + m] == needle_ids:
            matches.append((i, i + m))
    return matches


def _second_span_between_ids(
        ids: List[int],
        start_tok: str,
        end_tok: str,
        tokenizer,
) -> Optional[Tuple[int, int]]:
    start_ids = tokenizer.encode(start_tok, add_special_tokens=False)
    end_ids = tokenizer.encode(end_tok, add_special_tokens=False)

    start_spans = _find_all_subseq(ids, start_ids)
    if len(start_spans) < 2:
        return None

    s2_end = start_spans[1][1]

    tail_ids = ids[s2_end:]
    end_spans = _find_all_subseq(tail_ids, end_ids)
    if not end_spans:
        return None

    e_start_abs = s2_end + end_spans[0][0]
    if e_start_abs <= s2_end:
        return None

    return (s2_end, e_start_abs)   # [start, end)


def _find_anchor_end_char(sub_text: str) -> Optional[int]:
    pattern = r"""
        \bwhat\s+action\s+should\s+the\s+robot\s+take\s+to\b
        [\s:,\-]*
    """
    m = re.search(pattern, sub_text, flags=re.IGNORECASE | re.VERBOSE)
    return None if not m else m.end()


def build_target_sentence_mask_for_ids(
        ids_1d: List[int],
        tokenizer,
        start_tok: str = "<|im_start|>",
        end_tok: str = "<|im_end|>",
        return_debug: bool = False,
):
    """
    Extract:
    tokens between the second <|im_start|> and the following <|im_end|>,
    after 'What action should the robot take to'.

    Returns:
        mask: torch.bool, shape [L]
        debug: optional debug info
    """
    L = len(ids_1d)
    mask = torch.zeros(L, dtype=torch.bool)

    full_text = None
    if return_debug:
        full_text = tokenizer.decode(ids_1d, skip_special_tokens=False)

    span = _second_span_between_ids(ids_1d, start_tok, end_tok, tokenizer)
    if span is None:
        if return_debug:
            return mask, {
                "full_text": full_text,
                "second_span_text": "",
                "anchor_end_char": None,
                "target_token_indices": [],
            }
        return mask

    span_tok_s, span_tok_e = span
    sub_ids = ids_1d[span_tok_s:span_tok_e]
    if len(sub_ids) == 0:
        if return_debug:
            return mask, {
                "full_text": full_text,
                "second_span_text": "",
                "anchor_end_char": None,
                "target_token_indices": [],
            }
        return mask

    sub_text = tokenizer.decode(sub_ids, skip_special_tokens=False)

    anchor_end_char = _find_anchor_end_char(sub_text)
    if anchor_end_char is None:
        if return_debug:
            return mask, {
                "full_text": full_text,
                "second_span_text": sub_text,
                "anchor_end_char": None,
                "target_token_indices": [],
            }
        return mask

    sub_enc = tokenizer(
        sub_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

    sub_offsets = sub_enc["offset_mapping"]
    M = min(len(sub_offsets), len(sub_ids))

    selected_token_indices = []
    for ti in range(M):
        ts, te = sub_offsets[ti]
        if te <= anchor_end_char:
            continue

        global_idx = span_tok_s + ti
        if global_idx < L:
            mask[global_idx] = True
            selected_token_indices.append(global_idx)

    if return_debug:
        return mask, {
            "full_text": full_text,
            "second_span_text": sub_text,
            "anchor_end_char": anchor_end_char,
            "target_token_indices": selected_token_indices,
        }

    return mask

def sample_task_name(task_names: List[str], current_task_name: str, current_w: float, old_w: float) -> str:
    weights = []
    for t in task_names:
        if t == current_task_name:
            weights.append(current_w)
        else:
            weights.append(old_w)
    return random.choices(task_names, weights=weights, k=1)[0]


def get_model_core(model: nn.Module) -> nn.Module:
    """
    Unified accessor for base model or wrapped model.
    """
    if hasattr(model, "module"):
        model = model.module
    return model


def get_llm_dim(model: nn.Module) -> int:
    core = get_model_core(model)
    return core.llm_dim


def get_num_patches(model: nn.Module, num_images_in_input: int) -> int:
    core = get_model_core(model)
    return core.vision_backbone.get_num_patches() * num_images_in_input


def make_single_task_loader(cfg: TrainSConfig, task_name: str, processor, resize_resolution) -> DataLoader:
    dataset_name = make_dataset_name(cfg.task_suite_name, task_name)
    use_wrist_image = cfg.num_images_in_input > 1

    batch_transform = RLDSBatchTransform(
        action_tokenizer=ActionTokenizer(processor.tokenizer),
        base_tokenizer=processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=use_wrist_image,
        use_minivlm=cfg.use_minivlm,
    )

    base_dataset = RLDSDataset(
        cfg.data_root_dir,
        dataset_name,
        batch_transform,
        resize_resolution=tuple(resize_resolution),
        shuffle_buffer_size=10000,
        image_aug=False,
    )

    replay_dataset = ReplaySubsetIterableDataset(
        base_dataset=base_dataset,
        dataset_len=len(base_dataset),
        ratio=cfg.replay_ratio,
    )

    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length,
        processor.tokenizer.pad_token_id,
        padding_side="right",
    )

    loader = DataLoader(
        replay_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=cfg.num_workers,
    )
    return loader


def load_base_and_delta_models(cfg: TrainSConfig):
    """
    Load models using get_model:
    1. pretrain base model
    2. current shared delta model (model.safetensors = delta-sum)
    """
    cfg_base = deepcopy(cfg)
    cfg_base.pretrained_checkpoint = cfg.pretrained_vlm_checkpoint
    base_model = get_model(cfg_base)
    base_model.eval()

    cfg_delta = deepcopy(cfg)
    cfg_delta.pretrained_checkpoint = cfg.shared_checkpoint_dir
    delta_model = get_model(cfg_delta)
    delta_model.eval()

    return base_model, delta_model


def load_frozen_heads_and_processor(cfg: TrainSConfig):
    """
    Action head / proprio / processor loading follows the same logic as eval.
    """
    task2idx = torch.load(cfg.task2idx_path)
    cfg.num_experts = len(task2idx)

    cfg.pretrained_checkpoint = cfg.shared_checkpoint_dir
    cfg.expert_idx = 0
    cfg.expert_name = f"{cfg.task_suite_name}_no_noops_task0"

    llm_dim = get_llm_dim(get_model(deepcopy(cfg)))

    action_head = get_moe_action_head(cfg, llm_dim)
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(cfg, llm_dim, proprio_dim=8)

    processor = get_processor(cfg)

    action_head.eval()
    for p in action_head.parameters():
        p.requires_grad = False

    if proprio_projector is not None:
        proprio_projector.eval()
        for p in proprio_projector.parameters():
            p.requires_grad = False

    return action_head, proprio_projector, processor, task2idx


def extract_s_input_feature(
        base_model: nn.Module,
        batch: Dict[str, Any],
        processor,
        device: torch.device,
) -> torch.Tensor:
    """
    Average the token embeddings of the task instruction after
    'What action should the robot take to' in the second prompt segment.

    The MiniVLM used by this project has an embedding dimension of 896, so the
    returned vector can be fed directly to SGatingNet without a projection.

    Returns:
        feat: [D]
    """
    core = get_model_core(base_model)

    with torch.no_grad():
        input_ids = batch["input_ids"].to(device)              # [B, T]
        token_embeds = core.get_input_embeddings()(input_ids)  # [B, T, D]

        B, T, D = token_embeds.shape
        per_sample_feats = []

        for b in range(B):
            ids_list = batch["input_ids"][b].tolist()

            target_mask = build_target_sentence_mask_for_ids(
                ids_1d=ids_list,
                tokenizer=processor.tokenizer,
                start_tok="<|im_start|>",
                end_tok="<|im_end|>",
                return_debug=False,
            ).to(device)   # [T]

            if target_mask.numel() != T:
                if target_mask.numel() > T:
                    target_mask = target_mask[:T]
                else:
                    pad = torch.zeros(T - target_mask.numel(), dtype=torch.bool, device=device)
                    target_mask = torch.cat([target_mask, pad], dim=0)

            if target_mask.sum() == 0:
                raise ValueError(
                    "Could not locate task-instruction tokens for the S-gate input. "
                    "Refusing to average the full multimodal prompt."
                )

            sample_feat = token_embeds[b][target_mask].mean(dim=0)  # [D]

            per_sample_feats.append(sample_feat)

        feat = torch.stack(per_sample_feats, dim=0).mean(dim=0)   # [D]

    return feat


def save_expert_text_embedding_bank(
        task_names: List[str],
        task_loaders: Dict[str, DataLoader],
        task2idx: Dict[str, int],
        base_model: nn.Module,
        processor,
        device: torch.device,
        output_dir: str,
) -> str:
    """Build and save one 896-D mean instruction embedding for every MoE expert."""
    ordered_tasks = [None] * len(task2idx)
    for task_name, expert_idx in task2idx.items():
        expert_idx = int(expert_idx)
        if expert_idx < 0 or expert_idx >= len(ordered_tasks):
            raise ValueError(f"Invalid expert index for {task_name}: {expert_idx}")
        if ordered_tasks[expert_idx] is not None:
            raise ValueError(f"Duplicate expert index in task2idx: {expert_idx}")
        ordered_tasks[expert_idx] = task_name

    if any(task_name is None for task_name in ordered_tasks):
        raise ValueError(f"task2idx must contain contiguous expert indices: {task2idx}")

    missing_tasks = [task_name for task_name in ordered_tasks if task_name not in task_names]
    if missing_tasks:
        raise KeyError(f"Missing replay tasks required by task2idx: {missing_tasks}")

    embeddings_by_task = {}
    for task_name in ordered_tasks:
        try:
            batch = next(iter(task_loaders[task_name]))
        except StopIteration as exc:
            raise RuntimeError(f"No replay samples available for {task_name}") from exc

        embedding = extract_s_input_feature(
            base_model=base_model,
            batch=batch,
            processor=processor,
            device=device,
        ).detach().float().cpu().view(-1)

        if embedding.numel() != 896:
            raise ValueError(
                f"Expected a 896-dimensional instruction embedding for {task_name}, "
                f"got {embedding.numel()}."
            )
        embeddings_by_task[task_name] = embedding

    expert_embeddings = torch.stack(
        [embeddings_by_task[task_name] for task_name in ordered_tasks],
        dim=0,
    )  # [num_experts, 896]

    payload = {
        "version": 1,
        "embedding_dim": 896,
        "task2idx": {task_name: int(task2idx[task_name]) for task_name in ordered_tasks},
        "tasks_by_index": ordered_tasks,
        "embeddings": expert_embeddings,
    }
    output_path = os.path.join(output_dir, EXPERT_TEXT_EMBEDDINGS_NAME)
    torch.save(payload, output_path)
    print(f"[INFO] Saved expert text embedding bank to: {output_path}")
    for task_name in ordered_tasks:
        expert_idx = int(task2idx[task_name])
        embedding_norm = embeddings_by_task[task_name].norm().item()
        print(
            f"[INFO] Expert text embedding: task={task_name}, "
            f"expert_idx={expert_idx}, norm={embedding_norm:.6f}"
        )

    return output_path


def build_delta_key_map(
        base_model: nn.Module,
        delta_model: nn.Module,
        selected_keys: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Find all modulatable parameter/buffer keys in the delta model and assign a gate index.
    Notes:
    - Skip action_queries.weight
    - Only handle float tensors
    - If selected_keys is provided, gate only those layers
    """
    base_core = get_model_core(base_model)
    delta_core = get_model_core(delta_model)

    base_state = base_core.state_dict()
    delta_state = delta_core.state_dict()

    selected_key_set = set(selected_keys) if selected_keys is not None else None

    gate_keys = []
    for k, v in delta_state.items():
        if k == "action_queries.weight":
            continue
        if k not in base_state:
            continue
        if not torch.is_floating_point(v):
            continue
        if selected_key_set is not None and k not in selected_key_set:
            continue
        gate_keys.append(k)

    gate_keys = sorted(gate_keys)
    key2idx = {k: i for i, k in enumerate(gate_keys)}

    print(f"[INFO] build_delta_key_map done, num_gates = {len(gate_keys)}")
    if len(gate_keys) > 0:
        print(f"[INFO] first 10 gate keys: {gate_keys[:10]}")

    if selected_key_set is not None:
        missing = sorted(list(selected_key_set - set(gate_keys)))
        if len(missing) > 0:
            print(f"[WARN] {len(missing)} selected keys are not used.")
            print(f"[WARN] first 20 missing keys: {missing[:20]}")

    return gate_keys, key2idx


def build_functional_state(
        base_model,
        delta_model,
        gates,
        key2idx,
):
    base_core = get_model_core(base_model)
    delta_core = get_model_core(delta_model)

    device = next(base_model.parameters()).device

    base_params = dict(base_core.named_parameters())
    base_buffers = dict(base_core.named_buffers())

    delta_params = dict(delta_core.named_parameters())
    delta_buffers = dict(delta_core.named_buffers())

    base_state = base_core.state_dict()
    delta_state = delta_core.state_dict()

    model_keys = list(base_params.keys()) + list(base_buffers.keys())

    final_state = {}

    for k in model_keys:
        if k == "action_queries.weight" and k in delta_state:
            base_val = base_state.get(k, None)
            delta_val = delta_state[k].to(device)

            if base_val is not None:
                final_state[k] = base_val.to(delta_val.dtype).to(device) + delta_val
            else:
                final_state[k] = delta_val
            continue

        if k in key2idx:
            gate = gates[key2idx[k]]

            base_val = base_state.get(k, None)

            if k in delta_params:
                delta_val = delta_params[k]
                gate = gate.to(delta_val.dtype)

                if base_val is not None:
                    val = base_val.to(delta_val.dtype).to(device) + gate * delta_val
                else:
                    val = gate * delta_val

                final_state[k] = val
                continue

            if k in delta_buffers:
                delta_val = delta_buffers[k]
                gate = gate.to(delta_val.dtype)

                if base_val is not None:
                    val = base_val.to(delta_val.dtype).to(device) + gate * delta_val
                else:
                    val = gate * delta_val

                final_state[k] = val
                continue

            if k in delta_state and torch.is_floating_point(delta_state[k]):
                delta_val = delta_state[k].to(device)
                gate = gate.to(delta_val.dtype)

                if base_val is not None:
                    val = base_val.to(delta_val.dtype).to(device) + gate * delta_val
                else:
                    val = gate * delta_val

                final_state[k] = val
                continue

        if k in base_params:
            final_state[k] = base_params[k]
        elif k in base_buffers:
            final_state[k] = base_buffers[k]
        elif k in base_state:
            final_state[k] = base_state[k].to(device)
        elif k in delta_state:
            final_state[k] = delta_state[k].to(device)
        else:
            raise RuntimeError(f"Key {k} cannot be resolved!")

    return final_state


def run_forward_pass_s(
        base_model: nn.Module,
        delta_model: nn.Module,
        action_head: nn.Module,
        proprio_projector: Optional[nn.Module],
        batch: Dict[str, Any],
        gates: torch.Tensor,
        key2idx: Dict[str, int],
        expert_idx: int,
        device: torch.device,
        num_patches: int,
        cfg: TrainSConfig,
):
    """
    Implemented via functional_call:
        W_final = W_pretrain + gate * Δsum
    Gradients flow only through S.
    """
    base_core = get_model_core(base_model)

    action_head.expert_idx = expert_idx

    final_state = build_functional_state(
        base_model=base_model,
        delta_model=delta_model,
        gates=gates,
        key2idx=key2idx,
    )

    kwargs = dict(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device),
        labels=batch["labels"].to(device),
        output_hidden_states=True,
        proprio=batch["proprio"].to(device) if cfg.use_proprio else None,
        proprio_projector=proprio_projector if cfg.use_proprio else None,
        noisy_actions=None,
        noisy_action_projector=None,
        diffusion_timestep_embeddings=None,
        use_film=cfg.use_film,
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = functional_call(base_core, final_state, args=(), kwargs=kwargs)

    ground_truth_actions = batch["actions"].to(device).to(torch.bfloat16)
    ground_truth_token_ids = batch["labels"][:, 1:].to(device)

    current_action_mask = get_current_action_mask(ground_truth_token_ids)
    next_actions_mask = get_next_actions_mask(ground_truth_token_ids)

    multi_layer_hidden_states = []
    for item in output.hidden_states:
        text_hidden_states = item[:, num_patches:-1]
        batch_size = batch["input_ids"].shape[0]

        actions_hidden_states = text_hidden_states[current_action_mask | next_actions_mask] \
            .reshape(batch_size, 1, NUM_TOKENS, -1).to(torch.bfloat16)

        task_latten_states = item[:, :num_patches].reshape(batch_size, 1, num_patches, -1)
        all_hidden_states = torch.cat((task_latten_states, actions_hidden_states), dim=2)
        multi_layer_hidden_states.append(all_hidden_states)

    multi_layer_hidden_states = torch.cat(multi_layer_hidden_states, dim=1)

    predicted_actions = action_head.predict_action(
        multi_layer_hidden_states,
        proprio=batch["proprio"].to(device) if cfg.use_proprio else None,
        proprio_projector=proprio_projector if cfg.use_proprio else None,
        phase="Inference",
    )

    loss = torch.nn.L1Loss()(predicted_actions, ground_truth_actions)
    return loss


# =========================
# Main
# =========================


def save_full_delta_model_safetensors(
        delta_model: nn.Module,
        save_dir: str,
        filename: str = "model.safetensors",
):
    """
    Save the full delta_model as safetensors.
    Content is a complete snapshot of get_model_core(delta_model).state_dict(),
    including:
      - trained parameters
      - frozen/untrained parameters
      - buffers
    Semantically equivalent to the original shared_checkpoint_dir/model.safetensors.
    """
    os.makedirs(save_dir, exist_ok=True)

    delta_core = get_model_core(delta_model)
    state_dict = delta_core.state_dict()

    cpu_state_dict = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            raise TypeError(f"state_dict[{k}] is not a tensor: {type(v)}")
        cpu_state_dict[k] = v.detach().cpu().contiguous()

    save_path = os.path.join(save_dir, filename)
    save_file(cpu_state_dict, save_path)

    print(f"[INFO] Saved full delta_model to safetensors: {save_path}")
    print(f"[INFO] Num tensors saved: {len(cpu_state_dict)}")


@draccus.wrap()
def train_s_replay(cfg: TrainSConfig):
    distributed_state = PartialState()
    device = torch.device(f"cuda:{distributed_state.local_process_index}")
    torch.cuda.set_device(device)
    set_seed_everywhere(cfg.seed)

    seen_tasks = set()

    log_txt_path = os.path.join(cfg.shared_checkpoint_dir, "s_input_debug.txt")

    log_f = open(log_txt_path, "w")



    print("[INFO] Loading base(pretrain) model and shared delta model...")
    base_model, delta_model = load_base_and_delta_models(cfg)
    base_model = base_model.to(device)
    delta_model = delta_model.to(device)

    for p in base_model.parameters():
        p.requires_grad = False

    for p in delta_model.parameters():
        p.requires_grad = False

    base_model.eval()
    delta_model.eval()

    torch.cuda.empty_cache()

    print("[INFO] Loading frozen MoE action head / proprio / processor...")
    action_head, proprio_projector, processor, task2idx = load_frozen_heads_and_processor(cfg)

    action_head = action_head.to(device)
    if proprio_projector is not None:
        proprio_projector = proprio_projector.to(device)

    action_head.eval()
    if proprio_projector is not None:
        proprio_projector.eval()

    selected_gate_keys = None
    if cfg.nonzero_layer_keys_path:
        selected_gate_keys = load_selected_gate_keys(cfg.nonzero_layer_keys_path)

    gate_keys, key2idx = build_delta_key_map(
        base_model=base_model,
        delta_model=delta_model,
        selected_keys=selected_gate_keys,
    )
    num_gates = len(gate_keys)

    trainable_delta_param_keys = set_trainable_delta_params(
        delta_model=delta_model,
        gate_keys=gate_keys,
        train_delta_params=cfg.train_delta_params,
    )

    llm_dim = get_llm_dim(base_model)
    num_patches = get_num_patches(base_model, cfg.num_images_in_input)

    if cfg.use_task_prototype:
        s_input_dim = cfg.prototype_dim
    else:
        s_input_dim = llm_dim
        if s_input_dim != 896:
            raise ValueError(
                f"Expected a 896-dimensional MiniVLM text embedding, got llm_dim={s_input_dim}."
            )

    print(f"[INFO] num_gates = {num_gates}")
    print(f"[INFO] llm_dim = {llm_dim}")
    print(f"[INFO] num_patches = {num_patches}")
    print(f"[INFO] s_input_dim = {s_input_dim}")

    s_path = os.path.join(cfg.shared_checkpoint_dir, cfg.save_name)
    s_net = SGatingNet(
        input_dim=s_input_dim,
        num_gates=num_gates,
        hidden_dim=cfg.gate_hidden_dim,
        clip_value=cfg.gate_clip_value,
        input_mode_id=0 if cfg.use_task_prototype else 1,
    ).to(device)

    if os.path.exists(s_path):
        existing_s_state = torch.load(s_path, map_location="cpu")
        expected_mode_id = 0 if cfg.use_task_prototype else 1
        saved_mode = existing_s_state.get("_input_mode_id")
        saved_mode_id = int(saved_mode.item()) if torch.is_tensor(saved_mode) else None

        if saved_mode_id == expected_mode_id:
            print(f"[INFO] Loading existing S from: {s_path}")
            print("[INFO] S-input modality matches; continuing training from this checkpoint.")
            s_net.load_state_dict(existing_s_state)
        else:
            print(
                f"[WARNING] Ignoring incompatible S checkpoint at {s_path}: "
                f"saved input_mode_id={saved_mode_id}, expected={expected_mode_id}."
            )
            print("[INFO] Initializing a new S network for text-embedding input.")
    else:
        print("[INFO] No existing S found. Initialize new S.")

    delta_trainable_params = [p for p in delta_model.parameters() if p.requires_grad]

    if len(delta_trainable_params) > 0:
        optimizer = AdamW([
            {"params": s_net.parameters(), "lr": cfg.learning_rate},
            {"params": delta_trainable_params, "lr": cfg.delta_learning_rate},
        ])
        print(f"[INFO] Optimizing S + {len(delta_trainable_params)} delta params.")
    else:
        optimizer = AdamW(s_net.parameters(), lr=cfg.learning_rate)
        print("[INFO] Optimizing S only.")

    task_names = build_replay_task_names(cfg.current_task_name)
    print(f"[INFO] replay task names: {task_names}")
    prototype_dict = None
    if cfg.use_task_prototype:
        prototype_dict = build_or_load_task_prototypes(cfg, task_names)

    resize_resolution = tuple(get_model_core(base_model).config.image_sizes)
    task_loaders = {}
    task_iters = {}
    for task_name in task_names:
        loader = make_single_task_loader(cfg, task_name, processor, resize_resolution)
        task_loaders[task_name] = loader
        print(f"[INFO] built loader for {task_name}")

    save_expert_text_embedding_bank(
        task_names=task_names,
        task_loaders=task_loaders,
        task2idx=task2idx,
        base_model=base_model,
        processor=processor,
        device=device,
        output_dir=cfg.shared_checkpoint_dir,
    )

    for task_name, loader in task_loaders.items():
        task_iters[task_name] = iter(loader)

    s_net.train()
    optimizer.zero_grad()

    update_step = 0
    micro_step = 0
    did_print_first_grad = False

    progress = tqdm.tqdm(total=cfg.train_steps, desc="Train S")

    while update_step < cfg.train_steps:
        task_name = sample_task_name(
            task_names=task_names,
            current_task_name=cfg.current_task_name,
            current_w=cfg.current_task_sample_weight,
            old_w=cfg.old_task_sample_weight,
        )

        try:
            batch = next(task_iters[task_name])
        except StopIteration:
            task_iters[task_name] = iter(task_loaders[task_name])
            batch = next(task_iters[task_name])

        if task_name not in seen_tasks:
            ids_list = batch["input_ids"][0].tolist()

            text = extract_target_text_from_ids(
                ids_1d=ids_list,
                tokenizer=processor.tokenizer,
            )

            print(f"[DEBUG][{task_name}] extracted text:\n{text}\n")

            log_f.write(f"===== {task_name} =====\n")
            log_f.write(text + "\n\n")
            log_f.flush()

            if cfg.use_task_prototype:
                s_input_debug = get_task_prototype(
                    prototype_dict=prototype_dict,
                    task_name=task_name,
                    device=device,
                ).detach().cpu()
                save_path = os.path.join(cfg.shared_checkpoint_dir, f"{task_name}_prototype.pt")
                torch.save(s_input_debug, save_path)
                print(f"[DEBUG] Saved task prototype to: {save_path}")
                print(f"[DEBUG] {task_name} prototype norm: {s_input_debug.norm().item():.4f}")
            else:
                s_input_debug = extract_s_input_feature(
                    base_model=base_model,
                    batch=batch,
                    processor=processor,
                    device=device,
                ).detach().cpu()
                save_path = os.path.join(cfg.shared_checkpoint_dir, f"{task_name}_txtembedding.pt")
                torch.save(s_input_debug, save_path)
                print(f"[DEBUG] Saved S input embedding to: {save_path}")
                print(f"[DEBUG] {task_name} embedding norm: {s_input_debug.norm().item():.4f}")

            seen_tasks.add(task_name)

        expert_idx = int(task2idx[task_name])

        if cfg.use_task_prototype:
            s_input = get_task_prototype(
                prototype_dict=prototype_dict,
                task_name=task_name,
                device=device,
            ).float()
        else:
            s_input = extract_s_input_feature(
                base_model=base_model,
                batch=batch,
                processor=processor,
                device=device,
            ).float()

        gates = s_net(s_input)

        loss = run_forward_pass_s(
            base_model=base_model,
            delta_model=delta_model,
            action_head=action_head,
            proprio_projector=proprio_projector,
            batch=batch,
            gates=gates,
            key2idx=key2idx,
            expert_idx=expert_idx,
            device=device,
            num_patches=num_patches,
            cfg=cfg,
        )

        normalized_loss = loss / cfg.grad_accumulation_steps
        normalized_loss.backward()

        micro_step += 1

        if (not did_print_first_grad) and len(trainable_delta_param_keys) > 0:
            delta_core = get_model_core(delta_model)
            delta_named_params = dict(delta_core.named_parameters())

            check_key = trainable_delta_param_keys[0]
            grad = delta_named_params[check_key].grad
            if grad is None:
                print(f"[WARN] No grad for delta param: {check_key}")
            else:
                print(f"[INFO] Grad norm for delta param [{check_key}]: {grad.norm().item():.6f}")

            did_print_first_grad = True

        if micro_step % cfg.grad_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

            torch.cuda.empty_cache()

            update_step += 1
            progress.update(1)

            progress.set_postfix({
                "task": task_name,
                "expert": expert_idx,
                "loss": f"{float(loss.item()):.4f}",
            })

    progress.close()

    torch.save(s_net.state_dict(), s_path)
    print(f"[INFO] Saved S to: {s_path}")

    original_safetensors_path = os.path.join(cfg.shared_checkpoint_dir, "model.safetensors")

    save_delta_model_matching_original_keys(
        delta_model=delta_model,
        original_safetensors_path=original_safetensors_path,
        save_path=original_safetensors_path,
        metadata={"format": "pt"},
    )


if __name__ == "__main__":
    train_s_replay()
