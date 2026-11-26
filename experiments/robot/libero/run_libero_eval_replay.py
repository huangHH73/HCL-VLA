"""
run_libero_eval.py

Evaluates a trained policy in a LIBERO simulation benchmark task suite.
"""

from copy import deepcopy
import json
import logging
import os
import sys
import copy
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import time
from typing import Optional, Union, OrderedDict, Dict

import draccus
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from libero.libero import benchmark

import wandb

# Append project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_moe_action_head,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
)
from experiments.robot.robot_utils import (
    DATE_TIME,
    DATE,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK

EXPERT_TEXT_EMBEDDINGS_NAME = "expert_text_embeddings.pt"

def get_current_time():
    return time.strftime("%Y_%m_%d-%H_%M_%S")

# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 220,  # longest training demo has 193 steps
    TaskSuite.LIBERO_OBJECT: 280,  # longest training demo has 254 steps
    TaskSuite.LIBERO_GOAL: 300,  # longest training demo has 270 steps
    TaskSuite.LIBERO_10: 520,  # longest training demo has 505 steps
    TaskSuite.LIBERO_90: 400,  # longest training demo has 373 steps
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)



@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "mergevla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path
    pretrained_vlm_checkpoint: Union[str, Path] = "" # Pretrained VLM checkpoint path for MoE model merging
    use_minivlm: bool = True                         # If True, uses minivlm
    num_images_in_input: int = 2                     # Number of images in the VLA input (default: 1)
    load_moe: bool = False                           # Whether to load Mixture-of-Experts version model
    k_gate: int = 8                                  # k_gate
    action_head_layer_num: int = 1                   # The layer number of action head

    nonzero_layer_keys_path: Optional[str] = None

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    num_open_loop_steps: int = 8                     # Number of actions to execute open-loop before requerying policy
    unnorm_key: Union[str, Path] = ""                # Action un-normalization key

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL  # Task suite
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    initial_states_path: str = "DEFAULT"             # "DEFAULT", or path to initial states JSON file
    env_img_res: int = 256                           # Resolution for environment images (not policy input resolution)

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    local_log_dir: str = "./experiments/logs"        # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_entity: str = ""                           # WandB entity (configure before use)
    wandb_project: str = ""                          # WandB project (configure before use)

    seed: int = 7                                    # Random Seed (for reproducibility)

    # fmt: on
    phase: str = "Inference"
    eval_tasks: Optional[str] = None
    mask_key: Optional[str] = None

    gate_hidden_dim: int = 512
    gate_clip_value: float = 1.0
    s_save_name: str = "s_net.pt"

    prototype_dim: int = 896
    prototype_path: Optional[str] = None
    use_task_prototype: bool = False

class SGatingNet(torch.nn.Module):
    """
    Input an aggregated feature, output a gate per parameter tensor (per-tensor scalar gate)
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
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, num_gates),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        gates = self.net(x)
        gates = torch.tanh(gates) * self.clip_value
        return gates.squeeze(0)

def get_model_core(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "module"):
        model = model.module
    return model



def load_selected_gate_keys(nonzero_layer_keys_path: str):
    if not nonzero_layer_keys_path:
        raise ValueError("cfg.nonzero_layer_keys_path is empty!")
    if not os.path.exists(nonzero_layer_keys_path):
        raise FileNotFoundError(f"nonzero_layer_keys_path not found: {nonzero_layer_keys_path}")

    selected_keys = torch.load(nonzero_layer_keys_path, map_location="cpu")
    if not isinstance(selected_keys, list):
        raise TypeError(f"Expected List[str], got {type(selected_keys)}")

    selected_keys = [k for k in selected_keys if isinstance(k, str)]
    logger.info(f"Loaded {len(selected_keys)} selected gate keys from {nonzero_layer_keys_path}")
    return selected_keys

def validate_config(cfg: GenerateConfig) -> None:
    """Validate configuration parameters."""
    assert cfg.pretrained_checkpoint is not None, "pretrained_checkpoint must not be None!"

    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"

    # Validate task suite
    assert cfg.task_suite_name in [suite.value for suite in TaskSuite], f"Invalid task suite: {cfg.task_suite_name}"



def initialize_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    # Load model
    model = get_model(cfg)

    proprio_projector = get_proprio_projector(
        cfg,
        model.llm_dim,
        proprio_dim=8,  # 8-dimensional proprio for LIBERO
    )

    # Load action head if needed
    action_head = get_action_head(cfg, model.llm_dim)

    # Get processor if needed
    processor = None
    if cfg.model_family == "mergevla":
        processor = get_processor(cfg)
        check_unnorm_key(cfg, model)

    return model, action_head, proprio_projector, processor


def get_prototype_path(cfg: GenerateConfig) -> str:
    if cfg.prototype_path is not None and cfg.prototype_path != "":
        return cfg.prototype_path
    return os.path.join(cfg.pretrained_checkpoint, "prototype.pt")

def load_task_prototypes(cfg: GenerateConfig) -> Dict[str, torch.Tensor]:
    prototype_path = get_prototype_path(cfg)
    if not os.path.exists(prototype_path):
        raise FileNotFoundError(f"prototype file not found: {prototype_path}")

    prototype_dict = torch.load(prototype_path, map_location="cpu")
    if not isinstance(prototype_dict, dict):
        raise TypeError(f"prototype file must be Dict[str, Tensor], got {type(prototype_dict)}")

    final_dict = {}
    for k, v in prototype_dict.items():
        if not isinstance(k, str):
            continue
        if not torch.is_tensor(v):
            continue

        v = v.float().view(-1)
        if v.numel() != cfg.prototype_dim:
            raise ValueError(
                f"Prototype dim mismatch for {k}: expected {cfg.prototype_dim}, got {v.numel()}"
            )
        final_dict[k] = v

    logger.info(f"Loaded task prototypes from: {prototype_path}")
    logger.info(f"Prototype tasks: {sorted(final_dict.keys())}")

    return final_dict

def get_task_prototype(
        prototype_dict: Dict[str, torch.Tensor],
        task_name: str,
        device: torch.device,
) -> torch.Tensor:
    if task_name not in prototype_dict:
        raise KeyError(
            f"{task_name} not found in prototype_dict. "
            f"Available keys: {sorted(prototype_dict.keys())}"
        )
    return prototype_dict[task_name].to(device)


def extract_instruction_embedding(
        base_model: torch.nn.Module,
        processor,
        task_description: str,
        device: torch.device,
) -> torch.Tensor:
    """Return the mean token embedding of one LIBERO task instruction."""
    if not isinstance(task_description, str) or not task_description.strip():
        raise ValueError("task_description must be a non-empty string.")

    core = get_model_core(base_model)
    normalized_instruction = task_description.strip().lower()
    encoded = processor.tokenizer(
        normalized_instruction,
        add_special_tokens=False,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")

    if input_ids.numel() == 0:
        raise ValueError(f"Tokenizer produced no tokens for task description: {task_description!r}")

    with torch.no_grad():
        token_embeddings = core.get_input_embeddings()(input_ids)  # [1, T, D]

    if attention_mask is None:
        feat = token_embeddings.mean(dim=1).squeeze(0)
    else:
        mask = attention_mask.to(device=device, dtype=token_embeddings.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        feat = ((token_embeddings * mask).sum(dim=1) / denom).squeeze(0)

    if feat.numel() != 896:
        raise ValueError(
            f"Expected a 896-dimensional MiniVLM text embedding, got {feat.numel()}."
        )

    return feat


def load_expert_text_embedding_bank(
        checkpoint_dir: Union[str, Path],
        task2idx: Dict[str, int],
):
    """Load and validate the text embedding associated with every Action Head expert."""
    bank_path = os.path.join(str(checkpoint_dir), EXPERT_TEXT_EMBEDDINGS_NAME)
    if not os.path.exists(bank_path):
        raise FileNotFoundError(
            f"Expert text embedding bank not found: {bank_path}. "
            "Run train_replay.py first to create it."
        )

    payload = torch.load(bank_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Invalid expert text embedding bank type: {type(payload)}")

    embedding_dim = int(payload.get("embedding_dim", -1))
    tasks_by_index = payload.get("tasks_by_index")
    embeddings = payload.get("embeddings")
    saved_task2idx = payload.get("task2idx")

    if embedding_dim != 896:
        raise ValueError(f"Expected embedding_dim=896 in {bank_path}, got {embedding_dim}")
    if not isinstance(tasks_by_index, list):
        raise TypeError(f"tasks_by_index must be a list in {bank_path}")
    if not torch.is_tensor(embeddings) or embeddings.ndim != 2:
        raise TypeError(f"embeddings must be a rank-2 tensor in {bank_path}")
    if tuple(embeddings.shape) != (len(task2idx), 896):
        raise ValueError(
            f"Expected expert embedding shape {(len(task2idx), 896)}, "
            f"got {tuple(embeddings.shape)}"
        )
    if len(tasks_by_index) != len(task2idx):
        raise ValueError("tasks_by_index and task2idx contain different numbers of experts")

    expected_task2idx = {task_name: int(expert_idx) for task_name, expert_idx in task2idx.items()}
    if saved_task2idx != expected_task2idx:
        raise ValueError(
            f"Expert text embedding mapping does not match task2idx.pt: "
            f"saved={saved_task2idx}, current={expected_task2idx}"
        )

    for expert_idx, task_name in enumerate(tasks_by_index):
        if task_name not in expected_task2idx or expected_task2idx[task_name] != expert_idx:
            raise ValueError(
                f"Invalid task/expert ordering at index {expert_idx}: {task_name}"
            )

    logger.info(f"Loaded expert text embedding bank from: {bank_path}")
    return embeddings.float(), tasks_by_index


def select_expert_by_text_similarity(
        query_embedding: torch.Tensor,
        expert_embeddings: torch.Tensor,
        tasks_by_index,
):
    """Select the expert whose saved instruction embedding has maximum cosine similarity."""
    query_embedding = query_embedding.detach().float().cpu().view(1, -1)
    expert_embeddings = expert_embeddings.detach().float().cpu()

    if query_embedding.shape[1] != expert_embeddings.shape[1]:
        raise ValueError(
            f"Query/expert embedding dimension mismatch: "
            f"query={query_embedding.shape[1]}, experts={expert_embeddings.shape[1]}"
        )

    similarities = F.cosine_similarity(
        expert_embeddings,
        query_embedding.expand_as(expert_embeddings),
        dim=1,
        eps=1e-8,
    )
    selected_expert_idx = int(similarities.argmax().item())
    selected_task_name = tasks_by_index[selected_expert_idx]

    similarity_by_task = {
        task_name: float(similarities[expert_idx].item())
        for expert_idx, task_name in enumerate(tasks_by_index)
    }
    sorted_scores = sorted(similarity_by_task.items(), key=lambda item: item[1], reverse=True)
    top1_score = sorted_scores[0][1]
    top2_score = sorted_scores[1][1] if len(sorted_scores) > 1 else None
    margin = top1_score - top2_score if top2_score is not None else None

    return selected_expert_idx, selected_task_name, similarity_by_task, margin


def load_base_and_delta_models(cfg):
    from experiments.robot.robot_utils import get_model
    from copy import deepcopy

    cfg_base = deepcopy(cfg)
    cfg_base.pretrained_checkpoint = cfg.pretrained_vlm_checkpoint
    base_model = get_model(cfg_base)

    cfg_delta = deepcopy(cfg)
    cfg_delta.pretrained_checkpoint = cfg.pretrained_checkpoint
    delta_model = get_model(cfg_delta)

    base_model.eval()
    delta_model.eval()

    return base_model, delta_model

def build_delta_key_map(base_model, delta_model, selected_keys=None):
    base_state = base_model.state_dict()
    delta_state = delta_model.state_dict()

    selected_key_set = set(selected_keys) if selected_keys is not None else None

    keys = []
    for k, v in delta_state.items():
        if k == "action_queries.weight":
            continue
        if k not in base_state:
            continue
        if not torch.is_floating_point(v):
            continue
        if selected_key_set is not None and k not in selected_key_set:
            continue
        keys.append(k)

    keys = sorted(keys)
    key2idx = {k: i for i, k in enumerate(keys)}

    logger.info(f"Number of eval gates = {len(keys)}")
    if len(keys) > 0:
        logger.info(f"First 10 eval gate keys: {keys[:10]}")

    return keys, key2idx

def merge_with_s(base_model, delta_model, gates, key2idx):
    base_sd = base_model.state_dict()
    delta_sd = delta_model.state_dict()

    all_keys = set(base_sd.keys()) | set(delta_sd.keys())
    final_sd = OrderedDict()

    for k in all_keys:

        if k == "action_queries.weight" and k in delta_sd:
            if k in base_sd:
                final_sd[k] = base_sd[k] + delta_sd[k]
            else:
                final_sd[k] = delta_sd[k]
            continue

        if k in delta_sd and k in key2idx and torch.is_floating_point(delta_sd[k]):
            gate = gates[key2idx[k]].to(delta_sd[k].dtype)

            if k in base_sd:
                final_sd[k] = base_sd[k] + gate * delta_sd[k]
            else:
                final_sd[k] = gate * delta_sd[k]

        else:
            if k in base_sd and k in delta_sd:
                if torch.is_floating_point(delta_sd[k]):
                    final_sd[k] = base_sd[k] + delta_sd[k]
                else:
                    final_sd[k] = delta_sd[k]
            elif k in base_sd:
                final_sd[k] = base_sd[k]
            elif k in delta_sd:
                final_sd[k] = delta_sd[k]

    return final_sd



def initialize_moe_model_with_s(
        cfg,
        s_net,
        base_model,
        delta_model,
        key2idx,
        task_name: str,
        task_description: str,
        prototype_dict: Optional[Dict[str, torch.Tensor]] = None,
):
    from experiments.robot.robot_utils import get_model
    from copy import deepcopy

    # 1. Construct a model for structure
    model = get_model(cfg)

    device = torch.device("cuda")
    model = model.to(device)
    base_model = base_model.to(device)
    delta_model = delta_model.to(device)

    # The tokenizer must match the model prompt/token vocabulary used in training.
    processor = get_processor(cfg)

    # 2. Construct S input from either the legacy prototype or the instruction text.
    if cfg.use_task_prototype:
        assert prototype_dict is not None, "prototype_dict must not be None when use_task_prototype=True"
        feat = get_task_prototype(
            prototype_dict=prototype_dict,
            task_name=task_name,
            device=device,
        )  # [prototype_dim]
    else:
        feat = extract_instruction_embedding(
            base_model=base_model,
            processor=processor,
            task_description=task_description,
            device=device,
        )  # [896]

    gates = s_net(feat.float())  # [num_gates]

    # 4. Merge weights
    final_sd = merge_with_s(
        base_model,
        delta_model,
        gates,
        key2idx,
    )

    model.load_state_dict(final_sd, strict=False)

    # ===== Keep original logic below =====
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8).to(device)
    action_head = get_moe_action_head(cfg, model.llm_dim).to(device)

    check_unnorm_key(cfg, model)

    return model, action_head, proprio_projector, processor

def check_unnorm_key(cfg: GenerateConfig, model) -> None:
    """Check that the model contains the action un-normalization key."""
    # Initialize unnorm_key
    unnorm_key = cfg.expert_name

    # In some cases, the key must be manually modified (e.g. after training on a modified version of the dataset
    # with the suffix "_no_noops" in the dataset name)
    if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"

    assert unnorm_key in model.norm_stats, f"Action un-norm key {unnorm_key} not found in VLA `norm_stats`!"

    # Set the unnorm_key in cfg
    cfg.unnorm_key = unnorm_key



def setup_logging(cfg: GenerateConfig):
    """Set up logging to file and optionally to wandb."""
    # Create run ID
    run_id = f"{DATE_TIME}-{cfg.model_family}-EVAL-{cfg.task_suite_name}-{cfg.num_trials_per_task}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"

    cfg.local_log_dir = os.path.join(cfg.local_log_dir, DATE)

    # Set up local logging
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to local log file: {local_log_filepath}")

    # Initialize Weights & Biases logging if enabled
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    # Log config
    log_file.write(f"{get_current_time()} ---------------> python file: run_libero_eval.py\n")
    logger.info(f"Task suite: {cfg.task_suite_name}")
    log_file.write(f"{get_current_time()} ---------------> Task suite: {cfg.task_suite_name}\n")
    if cfg.load_moe:
        logger.info(f"Task suite identity: {cfg.expert_name}")
        log_file.write(f"{get_current_time()} ---------------> Task suite identity: {cfg.expert_name}\n")
        logger.info(f"Expert idx: {cfg.expert_idx}")
        log_file.write(f"{get_current_time()} ---------------> Expert idx: {cfg.expert_idx}\n")
    logger.info(f"num_images_in_input: {cfg.num_images_in_input}")
    log_file.write(f"{get_current_time()} ---------------> num_images_in_input: {cfg.num_images_in_input}\n")
    logger.info(f"Use MoE Version: {cfg.load_moe}")
    log_file.write(f"{get_current_time()} ---------------> Use MoE Version: {cfg.load_moe}\n")
    logger.info(f"Num trials per task: {cfg.num_trials_per_task}")
    log_file.write(f"{get_current_time()} ---------------> Num trials per task: {cfg.num_trials_per_task}\n")
    logger.info(f"Pretrained VLM checkpoint path: {cfg.pretrained_vlm_checkpoint}")
    log_file.write(f"{get_current_time()} ---------------> Pretrained VLM checkpoint path: {cfg.pretrained_vlm_checkpoint}\n")
    logger.info(f"Checkpoint path: {cfg.pretrained_checkpoint}\n")
    log_file.write(f"{get_current_time()} ---------------> Checkpoint path: {cfg.pretrained_checkpoint}\n\n{'-'*120}\n\n")

    return log_file, local_log_filepath, run_id



def log_message(message: str, log_file=None):
    """Log a message to console and optionally to a log file."""
    logger.info(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()



def load_initial_states(cfg: GenerateConfig, task_suite, task_id: int, task_name: str, log_file=None):
    """Load initial states for the given task."""
    # Get default initial states for the task
    initial_states = task_suite.get_task_init_states(task_id)

    # If using custom initial_states file
    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            all_initial_states = json.load(f)
        log_message(
            f"{get_current_time()} ---------------> Using initial states from {cfg.initial_states_path}",
            log_file,
        )
        return initial_states, all_initial_states

    # Default initial states
    log_message(f"{get_current_time()} ---------------> Using default initial states", log_file)

    # Generate full key name for dataset_statistics.json
    # e.g. task_name = "task0" -> "libero_goal_no_noops_task0"
    cfg.expert_name = f"{cfg.task_suite_name}_no_noops_{task_name}"

    return initial_states, None





def prepare_observation(obs, resize_size):
    """Prepare observation for policy input."""
    # Get preprocessed images
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    # Resize images to size expected by model
    img_resized = resize_image_for_policy(img, resize_size)
    wrist_img_resized = resize_image_for_policy(wrist_img, resize_size)

    # Prepare observations dict
    observation = {
        "full_image": img_resized,
        "wrist_image": wrist_img_resized,
        "state": np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
    }

    return observation, img  # Return both processed observation and original image for replay



def process_action(action, model_family):
    """Process action before sending to environment."""
    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
    action = normalize_gripper_action(action, binarize=True)

    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    if model_family == "mergevla":
        action = invert_gripper_action(action)

    return action



def run_episode(
        cfg: GenerateConfig,
        env,
        task_description: str,
        model,
        resize_size,
        processor=None,
        action_head=None,
        proprio_projector=None,
        initial_state=None,
):
    """Run a single episode in the environment."""
    # Reset environment
    env.reset()

    # Set initial state if provided
    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    # Initialize action queue
    if cfg.num_open_loop_steps != NUM_ACTIONS_CHUNK:
        logger.warning(f"cfg.num_open_loop_steps ({cfg.num_open_loop_steps}) does not match the NUM_ACTIONS_CHUNK "
              f"{NUM_ACTIONS_CHUNK} constant defined in prismatic.vla.constants! For best performance (in terms of "
              f"both speed and success rate), we recommend executing the full action chunk.")
    action_queue = deque(maxlen=cfg.num_open_loop_steps)

    # Setup
    t = 0
    replay_images = []
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]

    # Run episode
    success = False
    while t < max_steps + cfg.num_steps_wait:
        # Do nothing for the first few timesteps to let objects stabilize
        if t < cfg.num_steps_wait:
            obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
            t += 1
            continue

        # Prepare observation
        observation, img = prepare_observation(obs, resize_size)
        replay_images.append(img)

        # If action queue is empty, requery model
        if len(action_queue) == 0:
            # Query model to get action
            actions = get_action(
                cfg,
                model,
                observation,
                task_description,
                processor=processor,
                action_head=action_head,
                proprio_projector=proprio_projector,
                use_minivlm=cfg.use_minivlm
            )

            action_queue.extend(actions)

        # Get action from queue
        action = action_queue.popleft()

        # Process action
        action = process_action(action, cfg.model_family)

        # Execute action in environment
        obs, reward, done, info = env.step(action.tolist())
        if done:
            success = True
            break
        t += 1

    return success, replay_images




def run_task(
        cfg: GenerateConfig,
        task_suite,
        task_name: str,
        task_id: int,
        model,
        resize_size,
        processor=None,
        action_head=None,
        proprio_projector=None,
        total_episodes=0,
        total_successes=0,
        log_file=None,
):
    """Run evaluation for a single task."""
    # Get task
    task = task_suite.get_task(task_id)

    # Get initial states
    initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, task_name, log_file)

    # Initialize environment and get task description
    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)

    # Start episodes
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
        log_message(f"{get_current_time()} ---------------> Task: {task_description} [{task_id+1} / {task_suite.n_tasks}]", log_file)

        # Handle initial state
        if cfg.initial_states_path == "DEFAULT":
            # Use default initial state
            initial_state = initial_states[episode_idx]
        else:
            # Get keys for fetching initial episode state from JSON
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"

            # Skip episode if expert demonstration failed to complete the task
            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping task {task_id} episode {episode_idx} due to failed expert demo!", log_file)
                continue

            # Get initial state
            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"{get_current_time()} ---------------> Starting episode {episode_idx+1}... ({cfg.num_trials_per_task} in total)", log_file)


        # Run episode
        success, replay_images = run_episode(
            cfg,
            env,
            task_description,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            initial_state,
        )

        # Update counters
        task_episodes += 1
        total_episodes += 1
        if success:
            task_successes += 1
            total_successes += 1

        # Save replay video
        save_rollout_video(
            replay_images, total_episodes, success=success, task_description=task_description, log_file=log_file, save_version=cfg.model_family,
            rollout_name=f'{cfg.task_suite_name}_{DATE_TIME}', task_idx=task_id
        )

        # Log results
        log_message(f"{get_current_time()} ---------------> Success: {success}", log_file)
        log_message(f"{get_current_time()} ---------------> # episodes completed so far: {total_episodes}", log_file)
        log_message(f"{get_current_time()} ---------------> # successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n", log_file)

    # Log task results
    task_success_rate = float(task_successes) / float(task_episodes) if task_episodes > 0 else 0
    total_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0

    log_message(f"{get_current_time()} ---------------> Current task success rate: {float(task_successes) / float(task_episodes)}", log_file)
    log_message(f"{get_current_time()} ---------------> Current total success rate: {float(total_successes) / float(total_episodes)}\n\n{'-'*120}\n", log_file)

    # close env
    env.close()
    del env

    # Log to wandb if enabled
    if cfg.use_wandb:
        wandb.log(
            {
                f"success_rate/{task_description}": task_success_rate,
                f"num_episodes/{task_description}": task_episodes,
            }
        )

    return total_episodes, total_successes



@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    """Main function to evaluate a trained policy on LIBERO benchmark tasks."""

    # ===== Load S network =====
    s_path = os.path.join(cfg.pretrained_checkpoint, cfg.s_save_name)
    assert os.path.exists(s_path), f"S network not found: {s_path}"

    base_model, delta_model = load_base_and_delta_models(cfg)

    prototype_dict = None
    if cfg.use_task_prototype:
        prototype_dict = load_task_prototypes(cfg)
        s_input_dim = cfg.prototype_dim
    else:
        llm_dim = get_model_core(base_model).llm_dim
        s_input_dim = llm_dim
        if s_input_dim != 896:
            raise ValueError(
                f"Expected a 896-dimensional MiniVLM text embedding, got llm_dim={s_input_dim}."
            )

    selected_gate_keys = None
    if cfg.nonzero_layer_keys_path:
        selected_gate_keys = load_selected_gate_keys(cfg.nonzero_layer_keys_path)

    gate_keys, key2idx = build_delta_key_map(
        base_model,
        delta_model,
        selected_keys=selected_gate_keys,
    )

    s_net = SGatingNet(
        input_dim=s_input_dim,
        num_gates=len(gate_keys),
        hidden_dim=cfg.gate_hidden_dim,
        clip_value=cfg.gate_clip_value,
        input_mode_id=0 if cfg.use_task_prototype else 1,
    ).cuda()

    s_state = torch.load(s_path, map_location="cpu")
    expected_mode_id = 0 if cfg.use_task_prototype else 1
    saved_mode = s_state.get("_input_mode_id")
    saved_mode_id = int(saved_mode.item()) if torch.is_tensor(saved_mode) else None
    if saved_mode_id != expected_mode_id:
        raise ValueError(
            f"Incompatible S checkpoint at {s_path}: saved input_mode_id={saved_mode_id}, "
            f"expected={expected_mode_id}. Retrain train_replay.py with text-embedding input first."
        )
    s_net.load_state_dict(s_state)
    s_net.eval()

    if cfg.eval_tasks is not None and isinstance(cfg.eval_tasks, str):
        cfg.eval_tasks = cfg.eval_tasks.split(",")  # "task1,task3" -> ["task1","task3"]


    # Task identify
    if cfg.load_moe:
        # load the expert info
        task2idx_path = os.path.join(cfg.pretrained_checkpoint, 'task2idx.pt')
        assert os.path.exists(task2idx_path), f"task2idx file not found at {task2idx_path}"
        task2idx = torch.load(task2idx_path)

        cfg.num_experts = len(task2idx)

        # Placeholder only, actual expert_name/expert_idx are set in the task loop below
        cfg.expert_name = None
        cfg.expert_idx = None
    else:
        cfg.expert_name = cfg.task_suite_name
    cfg.use_router = False

    # Validate configuration
    validate_config(cfg)

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # Initialize model and components
    # For MoE, do not initialize here; different tasks require different expert settings
    if not cfg.load_moe:
        model, action_head, proprio_projector, processor = initialize_model(cfg)
    else:
        model, action_head, proprio_projector, processor = None, None, None, None

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    # Setup logging
    log_file, local_log_filepath, run_id = setup_logging(cfg)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()

    # Get task2idx mapping
    task2idx_path = os.path.join(cfg.pretrained_checkpoint, 'task2idx.pt')
    task2idx = torch.load(task2idx_path)

    expert_embeddings, expert_tasks_by_index = load_expert_text_embedding_bank(
        checkpoint_dir=cfg.pretrained_checkpoint,
        task2idx=task2idx,
    )
    expert_routing_processor = get_processor(cfg)
    expert_routing_device = next(get_model_core(base_model).parameters()).device

    # If no eval_tasks specified, evaluate all tasks by default
    if cfg.eval_tasks is None:
        cfg.eval_tasks = list(task2idx.keys())  # e.g. ["task1", "task2", ...]

    # Initialize counters
    total_episodes, total_successes = 0, 0

    # Iterate over specified tasks
    for task_name in tqdm.tqdm(cfg.eval_tasks):
        assert task_name in task2idx, f"{task_name} not found in task2idx, available keys: {list(task2idx.keys())}"

        cfg.mask_key = task_name
        cfg.expert_name = f"{cfg.task_suite_name}_no_noops_{task_name}"

        task_id = int(task_name.replace("task", ""))

        # Get task description first
        task = task_suite.get_task(task_id)
        tmp_env, task_description = get_libero_env(
            task,
            cfg.model_family,
            resolution=cfg.env_img_res,
        )
        tmp_env.close()
        del tmp_env

        query_embedding = extract_instruction_embedding(
            base_model=base_model,
            processor=expert_routing_processor,
            task_description=task_description,
            device=expert_routing_device,
        )
        selected_expert_idx, selected_expert_task, similarity_by_task, similarity_margin = (
            select_expert_by_text_similarity(
                query_embedding=query_embedding,
                expert_embeddings=expert_embeddings,
                tasks_by_index=expert_tasks_by_index,
            )
        )
        cfg.expert_idx = selected_expert_idx

        logger.info(f"Expert text similarities: {similarity_by_task}")
        logger.info(
            f"Selected expert by text: expert_idx={selected_expert_idx}, "
            f"expert_task={selected_expert_task}, margin={similarity_margin}"
        )

        logger.info(
            f"Evaluating task: {task_name}, expert_idx={cfg.expert_idx}, "
            f"expert_name={cfg.expert_name}, description={task_description}"
        )

        if cfg.load_moe:
            model, action_head, proprio_projector, processor = initialize_moe_model_with_s(
                cfg,
                s_net,
                base_model,
                delta_model,
                key2idx,
                task_name=task_name,
                task_description=task_description,
                prototype_dict=prototype_dict,
            )

        total_episodes, total_successes = run_task(
            cfg,
            task_suite,
            task_name,
            task_id,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            total_episodes,
            total_successes,
            log_file,
        )

    # Calculate final success rate
    final_success_rate = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0

    log_message(f"{get_current_time()} ---------------> Final results:", log_file)
    log_message(f"{get_current_time()} ---------------> Total episodes: {total_episodes}", log_file)
    log_message(f"{get_current_time()} ---------------> Total successes: {total_successes}", log_file)
    log_message(f"{get_current_time()} ---------------> Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)\n\n{'-'*120}\n", log_file)

    # Log to wandb if enabled
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": final_success_rate,
                "num_episodes/total": total_episodes,
            }
        )
        wandb.save(local_log_filepath)

    # Close log file
    if log_file:
        log_file.close()

    return final_success_rate


if __name__ == "__main__":
    eval_libero()
