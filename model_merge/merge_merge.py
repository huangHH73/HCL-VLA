import os
import json
import copy
import torch
from tqdm import tqdm
import lightning as L
from enum import Enum
from pathlib import Path
from typing import List
import sys

from experiments.robot.libero.run_libero_eval import GenerateConfig
from experiments.robot.robot_utils import (
    get_model,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_moe_action_head,
    get_processor,
    get_proprio_projector,
)
from transformers import AutoConfig, AutoModelForVision2Seq
from prismatic.models import load
from prismatic.models.moe_model import svd
from fusion_bench.method import (
    TaskArithmeticAlgorithm, WeightedAverageAlgorithm,
    TiesMergingAlgorithm, TallMaskTaskArithmeticAlgorithm,
    TallMaskTiesMergingAlgorithm, TaskSingularVectorMerging,
    WUDIMerging, TallMaskTaskSingularVectorMerging, TallMaskWUDIMerging,
    EMRMerging, KnotsMerging, TallMaskKnotsMerging
)
from fusion_bench.modelpool import BaseModelPool

import shutil

LLM_DIM = 896
class TaskSuite(str, Enum):
    Task_0 = "task_0"
    Task_1 = "task_1"
    Task_2 = "task_2"
    Task_3 = "task_3"
    Task_4 = "task_4"
    Task_5 = "task_5"
    Task_6 = "task_6"
    Task_7 = "task_7"
    Task_8 = "task_8"
    Task_9 = "task_9"


    @classmethod
    def has(cls, value) -> bool:
        assert isinstance(value, (str, cls)), f"Value must be a string or {cls.__name__} Enum."
        value = value.value if isinstance(value, cls) else value # Get the string value if Enum
        return value in cls._value2member_map_

def invert_keys(all_keys, exclude_keys):
    return [k for k in all_keys if k not in exclude_keys]

def initialize_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    model = get_model(cfg)

    proprio_projector = get_proprio_projector(
        cfg,
        model.llm_dim,
        proprio_dim=8,  # 8-dimensional proprio for LIBERO
    )

    action_head = get_action_head(cfg, model.llm_dim)

    return model, action_head, proprio_projector

def initialize_moe_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    model = get_model(cfg)

    proprio_projector = get_proprio_projector(
        cfg,
        model.llm_dim,
        proprio_dim=8,  # 8-dimensional proprio for LIBERO
    )

    action_head = get_moe_action_head(cfg, model.llm_dim)

    return model, action_head, proprio_projector

def initialize_proprio_projector(llm_dim, proprio_dim=8, is_zero_init=True):
    from prismatic.models.projectors import ProprioProjector
    proprio_projector = ProprioProjector(
        llm_dim=llm_dim,
        proprio_dim=proprio_dim,
    ).to("cuda")
    proprio_projector = proprio_projector.to(torch.bfloat16).to("cuda")
    proprio_projector.eval()

    if is_zero_init:
        print("Zero initializing proprio projector.")
        with torch.no_grad():
            for name, param in proprio_projector.named_parameters():
                param.zero_()
    return proprio_projector

def initialize_action_head(llm_dim, is_zero_init=True):
    from prismatic.vla.constants import (ACTION_DIM)
    from prismatic.models.action_heads import L1RegressionActionHead

    action_head = L1RegressionActionHead(
        input_dim=llm_dim,
        hidden_dim=llm_dim,
        action_dim=ACTION_DIM,
    )

    action_head = action_head.to(torch.bfloat16).to("cuda")
    action_head.eval()

    if is_zero_init:
        print("Zero initializing action head.")
        with torch.no_grad():
            for name, param in action_head.named_parameters():
                param.zero_()
    return action_head


tasks = {
    "task0": TaskSuite.Task_0,
    "task1": TaskSuite.Task_1,
    "task2": TaskSuite.Task_2,
    "task3": TaskSuite.Task_3,
    "task4": TaskSuite.Task_4,
    "task5": TaskSuite.Task_5,
    "task6": TaskSuite.Task_6,
    "task7": TaskSuite.Task_7,
    "task8": TaskSuite.Task_8,
    "task9": TaskSuite.Task_9,
}

ckptsprosigmoid = {
    "task1": "",
    "task2": "",
    "task3": "",
    "task4": "",
    "task5": "",
    "task6": "",
    "task7": "",
    "task8": "",
    "task9": "",
}


def load_vlm(is_zero_init=True):
    vlm_path = "/pretrained_models/Pretrained-VLM"
    hf_token = 'your_hf_token'
    vlm = load(vlm_path, hf_token=hf_token, load_for_training=True)

    config = AutoConfig.from_pretrained("/pretrained_models/configs", trust_remote_code=True,local_files_only=True,)
    vla = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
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
    del old_state_dict

    # turn action_queries into zeros
    if is_zero_init:
        print("Zero initializing action queries.")
        with torch.no_grad():
            vla.action_queries.weight.zero_()
    vla.__class__.__module__ = "prismatic.extern.hf.modeling_prismatic"
    return vla

def save_vlm(checkpoint_dir):
    '''
    >>> checkpoint_dir = Path(os.path.join('pretrained_models', 'Pretrained-VLM'))
    >>> save_vlm(checkpoint_dir)
    '''
    pretrained_vlm = load_vlm(is_zero_init=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    pretrained_vlm.save_pretrained(checkpoint_dir)
    pretrained_vlm.state_dict()
    print(f"Saved merged checkpoint to {checkpoint_dir}")

def load_vlm_from_vla():
    vlm_path = "/pretrained_models/Pretrained-VLM"
    cfg = GenerateConfig(pretrained_checkpoint=vlm_path)
    model = get_model(cfg)

    return model


def load_merged_task_names(merged_ckpt_dir):
    task2idx_path = Path(merged_ckpt_dir) / "task2idx.pt"
    assert task2idx_path.exists(), f"task2idx.pt not found in {merged_ckpt_dir}"
    task2idx = torch.load(task2idx_path, map_location="cpu")
    task_names = [k for k, _ in sorted(task2idx.items(), key=lambda x: x[1])]
    return task_names

def load_merged_delta_vlm(merged_ckpt_dir):
    """
    Notes: VLM  delta full weight
    """
    model = AutoModelForVision2Seq.from_pretrained(
        merged_ckpt_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cpu")
    return model


def load_merged_proprio_projector(merged_ckpt_dir, llm_dim):
    ckpt_path = Path(merged_ckpt_dir) / "proprio_projector--checkpoint.pt"
    assert ckpt_path.exists(), f"proprio projector checkpoint not found: {ckpt_path}"

    model = initialize_proprio_projector(llm_dim=llm_dim, is_zero_init=False).to("cpu")
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd)
    return model

def get_algo(algo_name: str, exclude_keys=None, eval_task=None, return_all_masks: bool = False, WA_weights=[0.5, 0.5]):
    device="cuda"
    if algo_name == "TA":
        algorithm = TaskArithmeticAlgorithm(
            scaling_factor=1.0,
            exclude_keys=exclude_keys
        )
        device = "cpu"
    elif algo_name == "TATallMask":
        algorithm = TallMaskTaskArithmeticAlgorithm(
            tall_mask_lambda=0.7,
            eval_model_name=eval_task,
            exclude_keys=exclude_keys,
            return_all_masks=return_all_masks
        )
        device = "cpu"
    elif algo_name == "ties":
        if exclude_keys is None: exclude_keys = []
        algorithm = TiesMergingAlgorithm(
            scaling_factor=1.0,
            threshold=1, # 1 or 100 means no reset
            remove_keys=exclude_keys,
            merge_func="sum",
        )
        device = "cpu"
    elif algo_name == "ties_TallMask":
        if exclude_keys is None: exclude_keys = []
        algorithm = TallMaskTiesMergingAlgorithm(
            scaling_factor=1.0,
            threshold=100, # 1 or 100 means no reset
            remove_keys=exclude_keys,
            merge_func="sum",
            tall_mask_lambda=0.6,
            eval_model_name=eval_task,
            return_all_masks=return_all_masks
        )
        device = "cpu"
    elif algo_name == "tsv":
        algorithm = TaskSingularVectorMerging(
            alpha=1.0,
            exclude_keys=exclude_keys
        )
        device = "cpu"
    elif algo_name == "tsvTallMask":
        algorithm = TallMaskTaskSingularVectorMerging(
            alpha=1.0,
            exclude_keys=exclude_keys,
            tall_mask_lambda=0.6,
            eval_model_name=eval_task,
            return_all_masks=return_all_masks
        )
        device = "cpu"
    elif algo_name == "wudi":
        algorithm = WUDIMerging(
            iter_num=300,
            exclude_keys=exclude_keys
        )
        algorithm.fabric = L.Fabric(accelerator="cuda", devices=1)
    elif algo_name == "wudi_TallMask":
        exclude_keys.extend(["language_model.model.embed_tokens.weight", "language_model.lm_head.weight"])
        algorithm = TallMaskWUDIMerging(
            iter_num=300,
            exclude_keys=exclude_keys,
            tall_mask_lambda=0.6,
            eval_model_name=eval_task,
            return_all_masks=return_all_masks
        )
        algorithm.fabric = L.Fabric(accelerator="cuda", devices=1)
    elif algo_name == "knots":
        algorithm = KnotsMerging(
            exclude_keys=exclude_keys,
        )
    elif algo_name == "knots_TallMask":
        algorithm = TallMaskKnotsMerging(
            tall_mask_lambda=0.6,
            exclude_keys=exclude_keys,
            eval_model_name=eval_task,
            return_all_masks=return_all_masks
        )
    elif algo_name == "EMR":
        algorithm = EMRMerging(
            eval_model_name=eval_task,
            exclude_keys=exclude_keys,
            return_all_masks=return_all_masks
        )
        device = "cpu"
    elif algo_name == "weighted_average":
        algorithm = WeightedAverageAlgorithm(normalize=False, weights=WA_weights, exclude_keys=exclude_keys)
        device = "cpu"
    else:
        raise ValueError(f"Unknown algorithm name: {algo_name}")
    print(f"num_excluded_keys: {len(exclude_keys) if exclude_keys else 0}, algo_name: {algo_name}, eval_task: {eval_task if eval_task else 'None'}, return_all_masks: {return_all_masks}, WA_weights: {WA_weights}")
    return algorithm, device


def accumulate_vlm_delta_from_merged_and_new(
        old_merged_delta_vlm,
        new_task_vlm,
        pretrained_vlm,
        exclude_keys=None,
):
    """
    Incremental VLM delta update logic:

        new_merged_delta = old_merged_delta + (new_task_vlm - pretrained_vlm)

    Each key dtype follows old_merged_delta_vlm / out_sd current dtype.
    """
    out_model = copy.deepcopy(old_merged_delta_vlm).to("cpu")

    old_delta_sd = old_merged_delta_vlm.state_dict()
    new_task_sd = new_task_vlm.state_dict()
    pretrained_sd = pretrained_vlm.state_dict()
    out_sd = out_model.state_dict()

    if exclude_keys is None:
        exclude_keys = []

    for k in tqdm(out_sd.keys(), desc="Accumulate merged delta with new task delta"):
        if k not in old_delta_sd or k not in new_task_sd or k not in pretrained_sd:
            continue

        if not torch.is_floating_point(out_sd[k]):
            out_sd[k] = old_delta_sd[k].clone()
            continue

        if k in exclude_keys:
            out_sd[k] = old_delta_sd[k].clone()
            continue

        target_dtype = out_sd[k].dtype

        out_sd[k] = (
                old_delta_sd[k].to(target_dtype) +
                (
                        new_task_sd[k].to(target_dtype) -
                        pretrained_sd[k].to(target_dtype)
                )
        )

    out_model.load_state_dict(out_sd)
    return out_model


def load_merged_action_head(merged_ckpt_dir, k_gate, action_head_layer_num):
    from prismatic.models.action_heads import L1RegressionMoEActionHead
    from prismatic.vla.constants import ACTION_DIM

    ckpt_path = Path(merged_ckpt_dir) / "action_head--checkpoint.pt"
    assert ckpt_path.exists(), f"action head checkpoint not found: {ckpt_path}"

    old_task_names = load_merged_task_names(merged_ckpt_dir)
    num_experts = len(old_task_names)

    action_head = L1RegressionMoEActionHead(
        input_dim=LLM_DIM,
        hidden_dim=LLM_DIM,
        action_dim=ACTION_DIM,
        num_experts=num_experts,
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
    ).to("cpu", dtype=torch.bfloat16)

    sd = torch.load(ckpt_path, map_location="cpu")
    action_head.load_state_dict(sd)
    return action_head

def merge_linear_models(old_model, new_model, alpha_old, alpha_new):
    out_model = copy.deepcopy(old_model).to("cpu")
    old_sd = old_model.state_dict()
    new_sd = new_model.state_dict()
    out_sd = out_model.state_dict()

    for k in out_sd.keys():
        if k not in old_sd or k not in new_sd:
            continue
        out_sd[k] = (
                old_sd[k].to(torch.float32) * alpha_old +
                new_sd[k].to(torch.float32) * alpha_new
        ).to(out_sd[k].dtype)

    out_model.load_state_dict(out_sd)
    return out_model

def get_ah_block_idx(k: str):
    prefix = "model.mlp_resnet_blocks."
    if not k.startswith(prefix):
        return None

    parts = k.split(".")
    try:
        return int(parts[2])
    except Exception:
        return None


def relative_change_for_tensor(old_v, new_v, eps=1e-12):
    old_v = old_v.reshape(-1).float()
    new_v = new_v.reshape(-1).float()

    old_norm = torch.norm(old_v)
    diff_norm = torch.norm(new_v - old_v)

    if old_norm < eps:
        return None

    return diff_norm / (old_norm + eps)

def normalize_key(k: str) -> str:
    if k.startswith("module."):
        return k[len("module."):]
    return k


def normalize_state_dict_keys(sd):
    return {
        normalize_key(k): v
        for k, v in sd.items()
    }

def compute_block_similarity_and_alpha(
        old_sd,
        new_sd,
        share_layer_num,
        eps=1e-12,
):
    old_sd = normalize_state_dict_keys(old_sd)
    new_sd = normalize_state_dict_keys(new_sd)

    block_values = {i: [] for i in range(share_layer_num)}
    common_keys = sorted(set(old_sd.keys()) & set(new_sd.keys()))

    for k in common_keys:
        block_idx = get_ah_block_idx(k)

        if block_idx is None:
            continue
        if block_idx < 0 or block_idx >= share_layer_num:
            continue
        if old_sd[k].shape != new_sd[k].shape:
            continue

        d = relative_change_for_tensor(old_sd[k], new_sd[k], eps=eps)
        if d is None:
            continue

        block_values[block_idx].append(d)

    block_similarity = {}
    for i in range(share_layer_num):
        vals = block_values[i]
        if len(vals) == 0:
            block_similarity[i] = None
        else:
            d_i = torch.stack(vals).mean().item()
            block_similarity[i] = 1.0 / (1.0 + d_i)

    valid = [v for v in block_similarity.values() if v is not None]
    if len(valid) == 0:
        raise ValueError("No valid block similarity values.")

    min_s = min(valid)
    max_s = max(valid)
    min_alpha = 0.2
    max_alpha = 1.0

    block_alpha = {}
    for i in range(share_layer_num):
        s = block_similarity[i]

        if s is None:
            norm = 0.5
        elif abs(max_s - min_s) < eps:
            norm = 0.5
        else:
            norm = (s - min_s) / (max_s - min_s)

        block_alpha[i] = min_alpha + norm * (max_alpha - min_alpha)



    print("========== Block-wise AH Alpha ==========")
    for i in range(share_layer_num):
        print(
            f"Block {i:02d}: "
            f"similarity={block_similarity[i]:.6f}, "
            f"alpha_new={block_alpha[i]:.6f}, "
            f"alpha_old={1.0 - block_alpha[i]:.6f}"
        )

    return block_similarity, block_alpha


def merge(
        merged_tasks,
        algo_name,
        k_gate,
        action_head_layer_num,
        save_dir: str = "outputs",
        note: str = None,
        merged_ckpt_dir: str = None,
        dataset_name: str = "goal",
):
    if isinstance(algo_name, str):
        algo_name = [algo_name] * 2
    else:
        assert isinstance(algo_name, list), "algo_name should be a string or a list of two strings."
        if len(algo_name) == 1:
            algo_name = algo_name * 2
        assert len(algo_name) == 2, "algo_name should be a list of two strings."

    assert isinstance(merged_tasks, list), "merged_tasks should be a list."
    assert len(merged_tasks) >= 2, "Need at least two input sources to merge."

    incremental_mode = "merged" in merged_tasks

    if incremental_mode:
        assert merged_ckpt_dir is not None, "merged_ckpt_dir must be provided when 'merged' is in merged_tasks."
        old_task_names = load_merged_task_names(merged_ckpt_dir)
        new_task_names = [t for t in merged_tasks if t != "merged"]
        assert len(new_task_names) == 1, "Current design only supports adding one new task each time."
        new_task_name = new_task_names[0]
        final_task_names = old_task_names + [new_task_name]
    else:
        old_task_names = []
        new_task_names = merged_tasks
        new_task_name = None
        final_task_names = merged_tasks

    vlm_dict, head_dict, proprio_dict, stat = {}, {}, {}, []

    if not incremental_mode:
        for task in merged_tasks:
            assert task in tasks, f"Unknown task: {task}"
            assert task in ckptsprosigmoid, f"Checkpoint path for {task} not found."

            cfg = GenerateConfig(
                pretrained_checkpoint=ckptsprosigmoid[task],
                task_suite_name=tasks[task]
            )

            vlm, action_head, proprio_projector = initialize_model(cfg)

            vlm_dict[task] = vlm.to("cpu")
            head_dict[task] = action_head.to("cpu")
            proprio_dict[task] = proprio_projector.to("cpu")
            stat.append(vlm.norm_stats)

    else:
        pretrained_vlm = load_vlm_from_vla().to("cpu")
        merged_delta_vlm = load_merged_delta_vlm(merged_ckpt_dir).to("cpu")



        assert new_task_name in tasks, f"Unknown new task: {new_task_name}"
        assert new_task_name in ckptsprosigmoid, f"Checkpoint path for {new_task_name} not found."

        cfg_new = GenerateConfig(
            pretrained_checkpoint=ckptsprosigmoid[new_task_name],
            task_suite_name=tasks[new_task_name]
        )
        new_vlm, new_action_head, new_proprio_projector = initialize_model(cfg_new)

        # ===== VLM =====
        # old_merged_delta + (new_task - pretrained)
        vlm_dict[new_task_name] = new_vlm.to("cpu")

        # ===== Action Head =====
        head_dict["merged"] = load_merged_action_head(
            merged_ckpt_dir=merged_ckpt_dir,
            k_gate=k_gate,
            action_head_layer_num=action_head_layer_num,
        ).to("cpu")
        head_dict[new_task_name] = new_action_head.to("cpu")

        # ===== Proprio =====
        llm_dim_for_proprio = new_vlm.llm_dim
        proprio_dict["merged"] = load_merged_proprio_projector(
            merged_ckpt_dir=merged_ckpt_dir,
            llm_dim=llm_dim_for_proprio,
        ).to("cpu")
        proprio_dict[new_task_name] = new_proprio_projector.to("cpu")

        # ===== stat =====
        dataset_statistics_path = Path(merged_ckpt_dir) / "dataset_statistics.json"
        if dataset_statistics_path.exists():
            with open(dataset_statistics_path, "r") as f:
                old_stat = json.load(f)
            stat.append(old_stat)
        stat.append(new_vlm.norm_stats)

    stat = {k: v for d in stat for k, v in d.items()}

    if incremental_mode:
        processor = get_processor(cfg_new)
        llm_dim = new_vlm.llm_dim
    else:
        processor = get_processor(cfg)
        llm_dim = vlm.llm_dim


    ref_task = final_task_names[0]

    if not incremental_mode:
        benchmark_name = "libero_spatial_" + "_".join(final_task_names)
        identical_keys = get_identity_keys("model_merging", benchmark_name, list(vlm_dict.values()))
    else:
        identical_keys = []

    #####      VLM      #####
    AQ_keys = ["action_queries.weight"]
    VLM_exclude_keys = identical_keys + AQ_keys

    exclude_AQ_keys = invert_keys(load_vlm_from_vla().state_dict().keys(), AQ_keys)

    if not incremental_mode:
        model_dict = copy.deepcopy(vlm_dict)
        merged_vlm_TV_model, tall_masks = merge_module(
            model_dict,
            "vlm_noAQ",
            algo_name=algo_name[0],
            exclude_keys=VLM_exclude_keys
        )

        if tall_masks:
            for key, tall_mask in tall_masks.items():
                for k, v in tall_mask.items():
                    if k == 'rescaler':
                        continue
                    tall_masks[key][k] = v.to(torch.bool)
    else:
        # incremental VLM:
        # new_merged_delta = old_merged_delta + (new_task - pretrained)
        merged_vlm_TV_model = accumulate_vlm_delta_from_merged_and_new(
            old_merged_delta_vlm=merged_delta_vlm,
            new_task_vlm=vlm_dict[new_task_name],
            pretrained_vlm=pretrained_vlm,
            exclude_keys=VLM_exclude_keys,
        )
        tall_masks = None

    #####      VLM AQ      #####
    if not incremental_mode:
        model_dict = copy.deepcopy(vlm_dict)
        merged_AQ_model, _ = merge_module(
            model_dict,
            "AQ",
            algo_name=algo_name[1],
            exclude_keys=exclude_AQ_keys
        )
    else:
        old_num_tasks = len(old_task_names)

        merged_delta_vlm = load_merged_delta_vlm(merged_ckpt_dir).to("cpu")
        new_vlm_for_aq = vlm_dict[new_task_name].to("cpu")

        alpha_old = old_num_tasks / (old_num_tasks + 1)
        alpha_new = 1.0 / (old_num_tasks + 1)

        merged_AQ_model = copy.deepcopy(merged_delta_vlm).to("cpu")
        merged_aq_sd = merged_AQ_model.state_dict()
        old_sd = merged_delta_vlm.state_dict()
        new_sd = new_vlm_for_aq.state_dict()

        aq_key = "action_queries.weight"
        merged_aq_sd[aq_key] = (
                old_sd[aq_key].to(torch.float32) * alpha_old +
                new_sd[aq_key].to(torch.float32) * alpha_new
        ).to(merged_aq_sd[aq_key].dtype)

        merged_AQ_model.load_state_dict(merged_aq_sd)

    #####      Load checkpoint of AQ      #####
    sd = merged_vlm_TV_model.state_dict()
    sd['action_queries.weight'] = merged_AQ_model.state_dict()['action_queries.weight'].clone()
    merged_vlm_TV_model.load_state_dict(sd)

    #####      Projector      #####
    if not incremental_mode:
        model_dict = copy.deepcopy(proprio_dict)
        merged_proprio_projector, _ = merge_module(
            model_dict,
            "proprio_projector",
            algo_name=algo_name[1],
            llm_dim=llm_dim
        )
    else:
        old_num_tasks = len(old_task_names)
        alpha_old = old_num_tasks / (old_num_tasks + 1)
        alpha_new = 1.0 / (old_num_tasks + 1)

        merged_proprio_projector = merge_linear_models(
            old_model=proprio_dict["merged"],
            new_model=proprio_dict[new_task_name],
            alpha_old=alpha_old,
            alpha_new=alpha_new,
        )

    #####      Action Head      #####
    if not incremental_mode:
        ah_shared_dict = {}
        ah_expert_dict = {}
        ah_shared_keys = None
        ah_expert_keys = None

        for task_name, ah_model in head_dict.items():
            shared_model, expert_sd, shared_keys, expert_keys = split_action_head_model(
                ah_model,
                action_head_layer_num=action_head_layer_num,
                total_blocks=24,
                zero_for_expert=True,
            )
            ah_shared_dict[task_name] = shared_model
            ah_expert_dict[task_name] = expert_sd

            if ah_shared_keys is None:
                ah_shared_keys = shared_keys
                ah_expert_keys = expert_keys

        print(f"[AH] shared keys num = {len(ah_shared_keys)}")
        print(f"[AH] expert keys num = {len(ah_expert_keys)}")

        merged_action_head_shared, _ = merge_module(
            copy.deepcopy(ah_shared_dict),
            "action_head_shared",
            algo_name=algo_name[1],
            exclude_keys=ah_expert_keys,
            llm_dim=llm_dim,
        )

        merged_action_head = build_moe_action_head_from_split(
            shared_weight_model=merged_action_head_shared,
            expert_state_dicts=ah_expert_dict,
            full_expert_models_dict=head_dict,
            k_gate=k_gate,
            action_head_layer_num=action_head_layer_num,
        )
    else:
        old_num_tasks = len(old_task_names)
        old_moe_action_head = head_dict["merged"]
        new_single_action_head = head_dict[new_task_name]

        merged_action_head = build_incremental_moe_action_head(
            old_moe_action_head=old_moe_action_head,
            new_single_action_head=new_single_action_head,
            old_num_tasks=old_num_tasks,
            k_gate=k_gate,
            action_head_layer_num=action_head_layer_num,
        )


    #####      Save Model      #####
    len_model_dict = len(final_task_names)
    savename = f"merge_{len_model_dict}_{dataset_name}"

    savepath = Path(os.path.join(save_dir, savename))
    save(
        merged_vlm_TV_model,
        merged_proprio_projector,
        merged_action_head,
        processor,
        stat,
        final_task_names,
        savepath,
        tall_masks=tall_masks,
        source_ckpt_dir=merged_ckpt_dir
    )

    print("done")


def merge_module(model_dict, module_name, algo_name="TA", exclude_keys=None, eval_task=None, llm_dim=None, is_zero_init=False):
    if eval_task is not None: assert eval_task in model_dict.keys() is not None, f"eval_task {eval_task} not found in model_dict."

    print(f"merge module: {module_name} from models: {list(model_dict.keys())} using algorithm: {algo_name}")
    if algo_name == "weighted_average":
        len_model_dict = len(model_dict) - 1 if '_pretrained_' in model_dict else len(model_dict)
        WA_weights = [1/len_model_dict] * len_model_dict
    else:
        WA_weights = None
    algorithm, device = get_algo(algo_name, exclude_keys=exclude_keys, eval_task=eval_task, WA_weights=WA_weights, return_all_masks=True)
    for _, model in model_dict.items():
        model.to(device)
    if "average" not in algo_name: # add pretrained model
        print(f"Loading pretrained VLM for {module_name}.")
        if module_name == "vlm_noAQ" or module_name == "AQ":
            if '_pretrained_' not in model_dict:
                model_dict["_pretrained_"] = load_vlm_from_vla().to(device)
            else:
                print(f"Pretrained VLM already in model_dict of {module_name}.")
        else:
            assert llm_dim is not None, "llm_dim must be provided for proprio_projector and action_head."
            if module_name == "proprio_projector":
                model_dict["_pretrained_"] = initialize_proprio_projector(llm_dim, is_zero_init=is_zero_init).to(device)
            elif module_name == "action_head" or module_name == "AH_output_layer":
                model_dict["_pretrained_"] = initialize_action_head(llm_dim, is_zero_init=is_zero_init).to(device)
            else:
                raise ValueError(f"Unknown module name: {module_name}")
    model_pool = BaseModelPool(model_dict)
    merged_model = algorithm.run(model_pool)

    tall_masks = None
    if ("TallMask" in algo_name or 'EMR' in algo_name) and algorithm.return_all_masks:
        merged_model, tall_masks = merged_model # return_all_masks = True

    if eval_task:
        if "TallMask" in algo_name or 'EMR' in algo_name:
            merged_model = merged_model[eval_task]

        sd = merged_model.state_dict()
        if exclude_keys and module_name != "AQ" and module_name != "AH_output_layer":
            for k in exclude_keys:
                print(f"replace key: {k} from model {eval_task}")
                sd[k] = model_dict[eval_task].state_dict()[k].clone()
        merged_model.load_state_dict(sd)
    return merged_model, tall_masks

def build_moe_action_head_from_split(
        shared_weight_model,
        expert_state_dicts,
        full_expert_models_dict,
        k_gate,
        action_head_layer_num
):
    from prismatic.models.action_heads import L1RegressionMoEActionHead
    from prismatic.vla.constants import ACTION_DIM

    action_head = L1RegressionMoEActionHead(
        input_dim=LLM_DIM,
        hidden_dim=LLM_DIM,
        action_dim=ACTION_DIM,
        num_experts=len(expert_state_dicts),
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
    ).to("cpu", dtype=torch.bfloat16)

    with torch.no_grad():
        for _, param in action_head.named_parameters():
            param.zero_()

    sd = action_head.state_dict()
    shared_sd = shared_weight_model.state_dict()
    share_layer_num = 24 - action_head_layer_num

    shared_keys = [k for k in shared_sd.keys() if k in sd]
    for k in tqdm(shared_keys, desc="Load shared AH params"):
        sd[k] = shared_sd[k].clone()

    for k in tqdm(list(sd.keys()), desc="Load expert AH params"):
        if "router_layer_idx" in k:
            sd[k] = torch.tensor(share_layer_num - 1, dtype=torch.long)
            continue

        elif "mlp_resnet_moe_blocks" in k and "gating_factor" in k:
            name_list = k.split(".")
            idx = int(name_list[2])
            src_key = f"model.mlp_resnet_blocks.{share_layer_num + idx}.gating_factor"

            vals = []
            for _, expert_sd in expert_state_dicts.items():
                if src_key in expert_sd:
                    vals.append(expert_sd[src_key])

            if len(vals) > 0:
                sd[k] = torch.cat(vals).clone()
            continue

        elif "layer_norm2" in k or "model.fc2" in k:
            prefix, suffix = k.split(".")[:2], k.split(".")[-1]
            src_key = ".".join(prefix + [suffix])

            for expert_idx, (_, expert_sd) in enumerate(expert_state_dicts.items()):
                moe_key = ".".join(prefix) + f".experts.{expert_idx}." + suffix
                if src_key in expert_sd and moe_key in sd:
                    sd[moe_key] = expert_sd[src_key].clone()
            continue

        elif "mlp_resnet_moe_blocks" in k:
            name_list = k.split(".")
            idx = int(name_list[2])

            if "ffn" in k:
                src_key = ".".join([
                    name_list[0],
                    f"mlp_resnet_blocks.{share_layer_num + idx}",
                    name_list[3],
                    name_list[4],
                    name_list[-1],
                ])
            else:
                src_key = ".".join([
                    name_list[0],
                    f"mlp_resnet_blocks.{share_layer_num + idx}",
                    name_list[-4],
                    name_list[-1],
                ])

            for expert_idx, (_, expert_sd) in enumerate(expert_state_dicts.items()):
                if "ffn" in k:
                    moe_key = ".".join(name_list[:5]) + f".experts.{expert_idx}." + name_list[-1]
                else:
                    moe_key = ".".join(name_list[:4]) + f".experts.{expert_idx}." + name_list[-1]

                if src_key in expert_sd and moe_key in sd:
                    sd[moe_key] = expert_sd[src_key].clone()
            continue

        elif "film_gen" in k or "_self" in k:
            continue


    sd = create_gate_from_full_models(
        full_expert_models_dict,
        sd,
        k=k_gate,
        action_head_layer_num=action_head_layer_num,
    )

    action_head.load_state_dict(sd)
    print("MoE action head loaded from split shared/expert weights.")
    return action_head

def extract_shared_state_from_moe_action_head(moe_action_head):
    return {k: v.clone() for k, v in moe_action_head.state_dict().items()
            if "experts." not in k and ".routers." not in k}


def extract_expert_state_dicts_from_moe_action_head(moe_action_head, num_experts):
    moe_sd = moe_action_head.state_dict()
    expert_state_dicts = {i: {} for i in range(num_experts)}

    for k, v in moe_sd.items():
        if ".experts." in k:
            parts = k.split(".experts.")
            prefix = parts[0]
            rest = parts[1]
            expert_idx = int(rest.split(".")[0])
            suffix = ".".join(rest.split(".")[1:])

            if "mlp_resnet_moe_blocks" in k:
                name_list = k.split(".")
                block_idx = int(name_list[2])
                if "ffn" in k:
                    restored_key = ".".join([
                        name_list[0],
                        f"mlp_resnet_blocks.{24 - 1 + block_idx}",
                        name_list[3],
                        name_list[4],
                        name_list[-1],
                    ])
                else:
                    restored_key = ".".join([
                        name_list[0],
                        f"mlp_resnet_blocks.{24 - 1 + block_idx}",
                        name_list[-4],
                        name_list[-1],
                    ])
                expert_state_dicts[expert_idx][restored_key] = v.clone()
            else:
                # fc2 / layer_norm2
                if "model.fc2.experts" in k:
                    expert_state_dicts[expert_idx][f"model.fc2.{suffix}"] = v.clone()
                elif "layer_norm2.experts" in k:
                    expert_state_dicts[expert_idx][f"layer_norm2.{suffix}"] = v.clone()

    return expert_state_dicts


def build_incremental_moe_action_head(
        old_moe_action_head,
        new_single_action_head,
        old_num_tasks,
        k_gate,
        action_head_layer_num,
):
    from prismatic.models.action_heads import L1RegressionMoEActionHead
    from prismatic.vla.constants import ACTION_DIM

    new_num_experts = old_num_tasks + 1

    new_moe = L1RegressionMoEActionHead(
        input_dim=LLM_DIM,
        hidden_dim=LLM_DIM,
        action_dim=ACTION_DIM,
        num_experts=new_num_experts,
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
    ).to("cpu", dtype=torch.bfloat16)

    with torch.no_grad():
        for _, param in new_moe.named_parameters():
            param.zero_()

    old_moe_sd_raw = old_moe_action_head.state_dict()
    new_single_sd_raw = new_single_action_head.state_dict()
    new_moe_sd = new_moe.state_dict()

    old_moe_sd = normalize_state_dict_keys(old_moe_sd_raw)
    new_single_sd = normalize_state_dict_keys(new_single_sd_raw)

    old_num = old_num_tasks
    share_layer_num = 24 - action_head_layer_num

    new_task_shared_model, new_task_expert_sd, _, _ = split_action_head_model(
        new_single_action_head,
        action_head_layer_num=action_head_layer_num,
        total_blocks=24,
        zero_for_expert=True,
    )
    new_task_shared_sd = new_task_shared_model.state_dict()

    _, block_alpha = compute_block_similarity_and_alpha(
        old_sd=old_moe_sd,
        new_sd=new_task_shared_sd,
        share_layer_num=share_layer_num,
    )

    for k in new_moe_sd.keys():
        if ".experts." in k or ".routers." in k:
            continue

        if k not in old_moe_sd or k not in new_task_shared_sd:
            continue

        block_idx = get_ah_block_idx(k)

        if block_idx is not None and 0 <= block_idx < share_layer_num:
            alpha_new = block_alpha[block_idx]
            alpha_old = 1.0 - alpha_new

            new_moe_sd[k] = (
                    old_moe_sd[k].to(torch.float32) * alpha_old +
                    new_task_shared_sd[k].to(torch.float32) * alpha_new
            ).to(new_moe_sd[k].dtype)

        else:
            new_moe_sd[k] = old_moe_sd[k].clone()

    for k in new_moe_sd.keys():
        if ".experts." not in k:
            continue

        for old_idx in range(old_num):
            old_key = k.replace(f".experts.{old_num}", f".experts.{old_idx}")
            if f".experts.{old_idx}." in k:
                if k in old_moe_sd:
                    new_moe_sd[k] = old_moe_sd[k].clone()

    for k, v in old_moe_sd.items():
        if ".experts." in k or ".routers." in k:
            if k in new_moe_sd:
                new_moe_sd[k] = v.clone()

    share_layer_num = 24 - action_head_layer_num

    for k in list(new_moe_sd.keys()):
        if "router_layer_idx" in k:
            new_moe_sd[k] = torch.tensor(share_layer_num - 1, dtype=torch.long)
            continue

        elif "mlp_resnet_moe_blocks" in k and "gating_factor" in k:
            vals = []
            old_key = k.replace(f".experts.{old_num}.", f".experts.0.")
            continue

        elif "layer_norm2" in k or "model.fc2" in k:
            if f".experts.{old_num}." not in k:
                continue
            prefix, suffix = k.split(".")[:2], k.split(".")[-1]
            src_key = ".".join(prefix + [suffix])
            if src_key in new_task_expert_sd:
                new_moe_sd[k] = new_task_expert_sd[src_key].clone()
            continue

        elif "mlp_resnet_moe_blocks" in k:
            if f".experts.{old_num}." not in k:
                continue

            name_list = k.split(".")
            idx = int(name_list[2])

            if "ffn" in k:
                src_key = ".".join([
                    name_list[0],
                    f"mlp_resnet_blocks.{share_layer_num + idx}",
                    name_list[3],
                    name_list[4],
                    name_list[-1],
                ])
            else:
                src_key = ".".join([
                    name_list[0],
                    f"mlp_resnet_blocks.{share_layer_num + idx}",
                    name_list[-4],
                    name_list[-1],
                ])

            if src_key in new_task_expert_sd:
                new_moe_sd[k] = new_task_expert_sd[src_key].clone()
            continue

    for k, v in old_moe_sd.items():
        if ".routers." in k and k in new_moe_sd:
            new_moe_sd[k] = v.clone()

    gate_module_names = [
        f"model.mlp_resnet_blocks.{24 - action_head_layer_num - 1}.v_adapter.weight",
        f"model.mlp_resnet_blocks.{24 - action_head_layer_num - 1}.v_task.weight",
    ]
    gate_name_template = "model.gate.gate.{}.routers.{}"

    device = new_moe_sd[gate_name_template.format(0, 0)].device
    original_dtype = new_moe_sd[gate_name_template.format(0, 0)].dtype

    for idx, module_name in enumerate(gate_module_names):
        if module_name in new_single_sd:
            w = new_single_sd[module_name].clone().to(
                device, dtype=torch.float32, non_blocking=True
            )
            _, _, v = svd(w)
            v = v[:, :k_gate]
            gate_name = gate_name_template.format(idx, old_num)
            new_moe_sd[gate_name] = v.T.clone().to(original_dtype).to(device)

    new_moe_sd = append_new_task_gating_factor_to_moe(
        new_moe_sd=new_moe_sd,
        old_moe_sd=old_moe_sd,
        new_task_expert_sd=new_task_expert_sd,
        action_head_layer_num=action_head_layer_num,
    )

    new_moe.load_state_dict(new_moe_sd)
    return new_moe


def append_new_task_gating_factor_to_moe(new_moe_sd, old_moe_sd, new_task_expert_sd, action_head_layer_num):
    share_layer_num = 24 - action_head_layer_num
    for k in list(new_moe_sd.keys()):
        if "mlp_resnet_moe_blocks" in k and "gating_factor" in k:
            name_list = k.split(".")
            idx = int(name_list[2])
            src_key = f"model.mlp_resnet_blocks.{share_layer_num + idx}.gating_factor"

            vals = []

            old_vals = []
            for old_k, old_v in old_moe_sd.items():
                if old_k == k:
                    old_vals = [x.clone() for x in old_v.chunk(old_v.shape[0], dim=0)]
                    break

            if len(old_vals) > 0:
                vals.extend(old_vals)

            if src_key in new_task_expert_sd:
                vals.append(new_task_expert_sd[src_key].clone())

            if len(vals) > 0:
                new_moe_sd[k] = torch.cat(vals).clone().to(new_moe_sd[k].dtype)
    return new_moe_sd



def create_gate_from_full_models(full_expert_models_dict, moe_model_sd, k=8, action_head_layer_num=1):
    gate_module_names = [
        f"model.mlp_resnet_blocks.{24 - action_head_layer_num - 1}.v_adapter.weight",
        f"model.mlp_resnet_blocks.{24 - action_head_layer_num - 1}.v_task.weight",
    ]
    gate_name_template = "model.gate.gate.{}.routers.{}"

    device = moe_model_sd[gate_name_template.format(0, 0)].device
    original_dtype = moe_model_sd[gate_name_template.format(0, 0)].dtype

    for idx, module_name in enumerate(gate_module_names):
        for j, (_, expert_model) in enumerate(full_expert_models_dict.items()):
            expert_sd = expert_model.state_dict()

            if module_name not in expert_sd:
                print(f"[Gate Warning] {module_name} not found in full expert model state dict.")
                continue

            gate_name = gate_name_template.format(idx, j)
            w = expert_sd[module_name].clone().to(
                device, dtype=torch.float32, non_blocking=True
            )
            _, _, v = svd(w)
            v = v[:, :k]
            moe_model_sd[gate_name] = v.T.clone().to(original_dtype).to(device)
            print(f"{module_name} -> {gate_name}")

    return moe_model_sd


def split_action_head_model(action_head_model, action_head_layer_num, total_blocks=24, zero_for_expert=True):
    """
    Split a single action head into:
    1. shared_model: expert parameters zeroed out, excluded from shared merging
    2. expert_sd: only expert parameters

    Returns:
        shared_model, expert_sd, shared_keys, expert_keys
    """
    shared_model = copy.deepcopy(action_head_model)
    full_sd = action_head_model.state_dict()
    shared_sd = shared_model.state_dict()

    shared_keys, expert_keys = get_action_head_key_groups(
        full_sd, action_head_layer_num=action_head_layer_num, total_blocks=total_blocks
    )

    expert_sd = {k: full_sd[k].clone() for k in expert_keys}

    if zero_for_expert:
        for k in expert_keys:
            if k in shared_sd:
                shared_sd[k] = torch.zeros_like(shared_sd[k])

    shared_model.load_state_dict(shared_sd)

    return shared_model, expert_sd, shared_keys, expert_keys


def save(vla, proprio_projector, action_head, processor, stat, merged_tasks, checkpoint_dir, tall_masks=None, source_ckpt_dir=None):
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_dataset_statistics(stat, checkpoint_dir)

    torch.save({task: idx for idx, task in enumerate(merged_tasks)}, checkpoint_dir / "task2idx.pt")
    print("Saved task2idx dict.")

    processor.save_pretrained(checkpoint_dir)
    print("Saved processor.")

    vla.save_pretrained(checkpoint_dir)
    print("Saved VLA.")

    torch.save(proprio_projector.state_dict(), checkpoint_dir / "proprio_projector--checkpoint.pt")
    print("Saved proprio projector.")

    torch.save(action_head.state_dict(), checkpoint_dir / "action_head--checkpoint.pt")
    print("Saved action head.")

    if source_ckpt_dir is not None:
        source_s_net = Path(source_ckpt_dir) / "s_net.pt"
        target_s_net = checkpoint_dir / "s_net.pt"
        if source_s_net.exists():
            shutil.copy2(source_s_net, target_s_net)
            print(f"s_net.pt copied: {source_s_net} -> {target_s_net}")
        else:
            print(f"Source s_net.pt not found, skipping: {source_s_net}")

        source_prototype = Path(source_ckpt_dir) / "prototype.pt"
        target_prototype = checkpoint_dir / "prototype.pt"
        if source_prototype.exists():
            shutil.copy2(source_prototype, target_prototype)
            print(f"Prototype.pt copied: {source_prototype} -> {target_prototype}")
        else:
            print(f"Source prototype.pt not found, skipping: {source_prototype}")

    # ==================================================================

    print(f"Saved merged checkpoint to {checkpoint_dir}")


def get_action_head_key_groups(action_head_state_dict, action_head_layer_num, total_blocks=24):
    """
    Split action head parameters into shared/expert groups based on action_head_layer_num.
    1. shared_keys
    2. expert_keys

    Rules:
    - Last action_head_layer_num blocks of mlp_resnet_blocks -> expert
    - Output layer params (fc2 / layer_norm2) -> expert
    - gating_factor tied to expert blocks -> expert
    - film / self: skipped, not forced into shared/expert
    """
    share_layer_num = total_blocks - action_head_layer_num

    shared_keys = []
    expert_keys = []

    for k in action_head_state_dict.keys():
        if "model.mlp_resnet_blocks." in k:
            parts = k.split(".")
            try:
                block_idx = int(parts[2])
            except Exception:
                shared_keys.append(k)
                continue

            if block_idx >= share_layer_num:
                expert_keys.append(k)
            else:
                shared_keys.append(k)

        elif "fc2" in k or "layer_norm2" in k:
            expert_keys.append(k)

        elif "gating_factor" in k and "model.mlp_resnet_blocks." in k:
            parts = k.split(".")
            try:
                block_idx = int(parts[2])
            except Exception:
                shared_keys.append(k)
                continue

            if block_idx >= share_layer_num:
                expert_keys.append(k)
            else:
                shared_keys.append(k)

        elif "film" in k or "self" in k:
            shared_keys.append(k)

        else:
            shared_keys.append(k)

    return shared_keys, expert_keys


def save_dataset_statistics(dataset_statistics, run_dir):
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        json.dump(dataset_statistics, f_json, indent=2)

def load_moe_model(shared_weight_model, expert_models_dict, k_gate, action_head_layer_num):
    from prismatic.models.action_heads import L1RegressionMoEActionHead
    from prismatic.vla.constants import (ACTION_DIM)

    action_head = L1RegressionMoEActionHead(
        input_dim=LLM_DIM,
        hidden_dim=LLM_DIM,
        action_dim=ACTION_DIM,
        num_experts=len(expert_models_dict),
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
    ).to("cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in action_head.named_parameters():
            param.zero_()

    shared_keys = [x for x in list(shared_weight_model.state_dict().keys()) if x in list(action_head.state_dict().keys())]
    moe_keys = [k for k in action_head.state_dict().keys() if k not in shared_keys]

    share_layer_num = 24-action_head_layer_num

    sd = action_head.state_dict()
    for k in tqdm(shared_keys):
        sd[k] = shared_weight_model.state_dict()[k].clone()
    del shared_weight_model

    expert_sds = {}
    for k, v in expert_models_dict.items():
        expert_sds[k] = v.state_dict()

    for k in tqdm(moe_keys):
        if "gating_factor" in k:
            idx = int(k.split('.')[2])
            share_key = f"model.mlp_resnet_blocks.{share_layer_num+idx}.gating_factor"
            gating_factor = [expert_sd[share_key] for expert_sd in expert_sds.values()]
            gating_factor = torch.cat(gating_factor)
            sd[k] = gating_factor.clone()
            tqdm.write(f"{share_key} -> {k}")
        elif "router_layer_idx" in k:
            sd[k] = torch.tensor(share_layer_num-1, dtype=torch.long)
            tqdm.write(f"{k} -> {share_layer_num-1}")
        elif "experts.1." in k or "experts.2." in k or "experts.3." in k:
            continue
        elif "layer_norm2" in k or "model.fc2" in k:
            prefix, suffix = k.split(".")[:2], k.split(".")[-1]
            share_key = ".".join(prefix + [suffix])
            for idx, (expert_name, expert_sd) in enumerate(expert_sds.items()):
                moe_key = ".".join(prefix) + f".experts.{idx}." + suffix
                assert moe_key in sd, f"{moe_key} not in sd"
                sd[moe_key] = expert_sd[share_key].clone()
                tqdm.write(f"{share_key} [{expert_name}] -> {moe_key}")
        elif "film_gen" in k or "_self" in k:
            print(f"Skip key {k} in moe action head.")
        elif "mlp_resnet_moe_blocks" in k:
            name_list = k.split(".")
            idx = int(name_list[2])
            if "ffn" in k:
                share_key = ".".join([name_list[0], f"mlp_resnet_blocks.{share_layer_num+idx}", name_list[3], name_list[4], name_list[-1]])
            else:
                share_key = ".".join([name_list[0], f"mlp_resnet_blocks.{share_layer_num+idx}", name_list[-4], name_list[-1]])
            for expert_idx, (expert_name, expert_sd) in enumerate(expert_sds.items()):
                if "ffn" in k:
                    moe_key = ".".join(name_list[:5]) + f".experts.{expert_idx}." + name_list[-1]
                else:
                    moe_key = ".".join(name_list[:4]) + f".experts.{expert_idx}." + name_list[-1]
                assert share_key in expert_sd, f"{share_key} not in expert's sd"
                assert moe_key in sd, f"{moe_key} not in sd"
                sd[moe_key] = expert_sd[share_key].clone()
                tqdm.write(f"{share_key} [{expert_name}] -> {moe_key}")
        else:
            print(f"💡 Temporarily skip key {k}")

    sd = create_gate(expert_sds, sd, k=k_gate, action_head_layer_num=action_head_layer_num)

    action_head.load_state_dict(sd)
    print("MoE action head loaded.")
    return action_head

def create_gate(expert_sds, moe_model_sd, k=8, action_head_layer_num=1):
    gate_module_name = [
        f"model.mlp_resnet_blocks.{24-action_head_layer_num-1}.v_adapter.weight",
        f"model.mlp_resnet_blocks.{24-action_head_layer_num-1}.v_task.weight",
    ]
    gate_name_template = "model.gate.gate.{}.routers.{}"

    device = moe_model_sd[gate_name_template.format(0, 0)].device
    original_dtype = moe_model_sd[gate_name_template.format(0, 0)].dtype

    for idx, module_name in enumerate(gate_module_name):
        for j, (expert, expert_sd) in enumerate(expert_sds.items()):
            gate_name = gate_name_template.format(idx, j)
            w = expert_sd[module_name].clone().to(
                device, dtype=torch.float32, non_blocking=True
            )
            _, _, v = svd(w)
            v = v[:, :k]
            moe_model_sd[gate_name] = v.T.clone().to(original_dtype).to(device)
            print(f"{module_name} [{expert}] -> {gate_name}")
    return moe_model_sd

def get_identity_keys(path, benchmark, expert: List = None):
    filepath = os.path.join(path, f'{benchmark}_identical_keys.pt')

    if os.path.exists(filepath):
        print(f"Load identical keys at {filepath}.")
        return torch.load(filepath)

    assert expert is not None and len(expert) > 0, "expert must be provided if the identical keys does not exist."

    expert_sds = [e.state_dict() for e in expert]
    sd_base = load_vlm_from_vla().to("cpu").state_dict()

    common_keys = set(sd_base.keys())
    for sd in expert_sds:
        common_keys &= set(sd.keys())

    identical_keys = []

    for k in common_keys:
        tensors = [sd[k] for sd in expert_sds] + [sd_base[k]]

        same_meta = all(
            tensors[0].shape == t.shape and tensors[0].dtype == t.dtype
            for t in tensors[1:]
        )
        if not same_meta:
            continue

        same_value = all(torch.equal(tensors[0], t) for t in tensors[1:])
        if same_value:
            identical_keys.append(k)

    identical_keys = [k for k in expert_sds[0] if k in identical_keys]

    os.makedirs(path, exist_ok=True)
    torch.save(identical_keys, filepath)
    print(f"Saved identical keys of {benchmark} at {filepath}.")
    return identical_keys


def get_identity_keys_AH(expert: List = None):
    assert expert is not None and len(expert) > 0, "expert must be provided."

    expert_sds = [e.state_dict() for e in expert]

    common_keys = set(expert_sds[0].keys())
    for sd in expert_sds[1:]:
        common_keys &= set(sd.keys())

    identical_keys = []
    for k in common_keys:
        tensors = [sd[k] for sd in expert_sds]

        same_meta = all(
            tensors[0].shape == t.shape and tensors[0].dtype == t.dtype
            for t in tensors[1:]
        )
        if not same_meta:
            continue

        same_value = all(torch.equal(tensors[0], t) for t in tensors[1:])
        if same_value:
            identical_keys.append(k)

    identical_keys = [
        k for k in expert_sds[0]
        if k in identical_keys and "self" not in k and "film" not in k
    ]
    return identical_keys



if __name__ == "__main__":
    merged_tasks = ["merged", "task2"]
    merged_ckpt_dir = "/model_merging/outputs_spatial/merge_2_spatial"
    algo_name = ["hclvlm", "weighted_average"]
    action_head_layer_num = 1
    k_gate = 8

    merge(
        merged_tasks=merged_tasks,
        merged_ckpt_dir=merged_ckpt_dir,
        algo_name=algo_name,
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
        dataset_name="spatial",
    )
