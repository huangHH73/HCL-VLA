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

import shutil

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
    "task0": "",
    "task1": "",
}

def merge_vlm_delta_sum(vlm_dict, exclude_keys=None):
    print(f"[VLM Delta Sum] merging models: {list(vlm_dict.keys())}")

    base_model = load_vlm_from_vla().to("cpu")
    base_sd = base_model.state_dict()
    task_sds = {task_name: model.state_dict() for task_name, model in vlm_dict.items()}

    merged_sd = {}
    exclude_keys = set(exclude_keys or [])

    for k in tqdm(base_sd.keys(), desc="Merging VLM delta sum"):
        target_dtype = base_sd[k].dtype

        if k in exclude_keys:
            merged_sd[k] = torch.zeros_like(base_sd[k], dtype=target_dtype)
            continue

        delta_sum = torch.zeros_like(base_sd[k], dtype=target_dtype)

        for task_name, task_sd in task_sds.items():
            if k not in task_sd:
                raise KeyError(f"Key {k} not found in task model: {task_name}")

            delta_sum += (
                    task_sd[k].to(target_dtype) - base_sd[k].to(target_dtype)
            )

        merged_sd[k] = delta_sum

    base_model.load_state_dict(merged_sd, strict=False)
    print("[VLM Delta Sum] done.")
    return base_model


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


def compute_block_similarity_for_action_head(
        old_sd,
        new_sd,
        share_layer_num=21,
        eps=1e-12,
):
    """
    Compute similarity for blocks 0 ~ share_layer_num-1:
        d_l = mean relative change
        s_l = 1 / (1 + d_l)
    """
    block_values = {i: [] for i in range(share_layer_num)}

    common_keys = sorted(set(old_sd.keys()) & set(new_sd.keys()))

    for k in common_keys:
        block_idx = get_ah_block_idx(k)

        if block_idx is None:
            continue

        if block_idx < 0 or block_idx >= share_layer_num:
            continue

        old_v = old_sd[k]
        new_v = new_sd[k]

        if old_v.shape != new_v.shape:
            continue

        d = relative_change_for_tensor(old_v, new_v, eps=eps)

        if d is None:
            continue

        block_values[block_idx].append(d)

    block_similarity = {}

    for i in range(share_layer_num):
        vals = block_values[i]

        if len(vals) == 0:
            block_similarity[i] = None
            continue

        d_i = torch.stack(vals).mean().item()
        s_i = 1.0 / (1.0 + d_i)

        block_similarity[i] = s_i

    return block_similarity


def normalize_block_scores(block_similarity, share_layer_num=21, min_alpha=0.2, max_alpha=1.0):
    valid_scores = [v for v in block_similarity.values() if v is not None]

    min_s = min(valid_scores)
    max_s = max(valid_scores)

    norm_scores = {}

    for i in range(share_layer_num):
        s = block_similarity[i]

        if s is None or abs(max_s - min_s) < 1e-12:
            norm = 0.5
        else:
            norm = (s - min_s) / (max_s - min_s)

        alpha = min_alpha + norm * (max_alpha - min_alpha)
        norm_scores[i] = alpha

    return norm_scores


def blockwise_update_action_head_shared(
        old_action_head,
        new_action_head,
        share_layer_num=21,
        use_similarity_as_new_weight=True,
):
    """
    old_action_head: previous/old action head
    new_action_head: current/new action head

    For blocks 0~20:
        updated = (1-alpha_l) * old + alpha_l * new

    Blocks 21~23 are not handled here.
    """
    old_sd = old_action_head.state_dict()
    new_sd = new_action_head.state_dict()

    block_similarity = compute_block_similarity_for_action_head(
        old_sd,
        new_sd,
        share_layer_num=share_layer_num,
    )

    norm_scores = normalize_block_scores(
        block_similarity,
        share_layer_num=share_layer_num,
    )

    updated_model = copy.deepcopy(old_action_head)
    updated_sd = updated_model.state_dict()

    print("========== Block-wise AH shared update ==========")

    for i in range(share_layer_num):
        s_i = block_similarity[i]
        alpha_i = norm_scores[i]

        if not use_similarity_as_new_weight:
            alpha_i = 1.0 - alpha_i

        print(
            f"Block {i:02d}: "
            f"similarity={s_i:.6f}, "
            f"alpha_new={alpha_i:.6f}, "
            f"alpha_old={1.0 - alpha_i:.6f}"
        )

    for k in updated_sd.keys():
        block_idx = get_ah_block_idx(k)

        if block_idx is None:
            continue

        if block_idx < 0 or block_idx >= share_layer_num:
            continue

        if k not in old_sd or k not in new_sd:
            continue

        if old_sd[k].shape != new_sd[k].shape:
            continue

        alpha = norm_scores[block_idx]

        if not use_similarity_as_new_weight:
            alpha = 1.0 - alpha

        old_v = old_sd[k].to(updated_sd[k].dtype)
        new_v = new_sd[k].to(updated_sd[k].dtype)

        updated_sd[k] = (1.0 - alpha) * old_v + alpha * new_v

    updated_model.load_state_dict(updated_sd, strict=False)

    return updated_model, block_similarity, norm_scores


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

def merge(
        merged_tasks,
        algo_name,
        k_gate,
        action_head_layer_num,
        save_dir: str = "outputs",
        note: str = None,
        dataset_name: str = "goal",
):
    if isinstance(algo_name, str):
        algo_name = [algo_name] * 2
    else:
        assert isinstance(algo_name, list), "algo_name should be a string or a list of two strings."
        if len(algo_name) == 1:
            algo_name = algo_name * 2
        assert len(algo_name) == 2, "algo_name should be a list of two strings."

    assert isinstance(merged_tasks, list), "merged_tasks should be a list of task names."
    assert len(merged_tasks) >= 2, "Need at least two tasks to merge."

    vlm_dict, head_dict, proprio_dict, stat = {}, {}, {}, []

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

    stat = {k: v for d in stat for k, v in d.items()}
    processor = get_processor(cfg)
    llm_dim = vlm.llm_dim


    ref_task = merged_tasks[0]

    #identical_keys = get_identity_keys("model_merging", "libero_goal_task1_task2", list(vlm_dict.values()))
    identical_keys = get_identity_keys("model_merging", "libero_spatial_task1_task2", list(vlm_dict.values()))


    #####      VLM      #####
    AQ_keys = ["action_queries.weight"]
    VLM_exclude_keys = identical_keys + AQ_keys

    exclude_AQ_keys = invert_keys(vlm_dict[ref_task].state_dict().keys(), AQ_keys)

    model_dict = copy.deepcopy(vlm_dict)
    merged_vlm_TV_model = merge_vlm_delta_sum(
        model_dict,
        exclude_keys=VLM_exclude_keys
    )

    tall_masks = None



    #####      VLM AQ      #####
    model_dict = copy.deepcopy(vlm_dict)
    merged_AQ_model, _ = merge_module(
        model_dict,
        "AQ",
        algo_name=algo_name[1],
        exclude_keys=exclude_AQ_keys
    )

    #####      Load checkpoint of AQ      #####
    sd = merged_vlm_TV_model.state_dict()
    sd['action_queries.weight'] = merged_AQ_model.state_dict()['action_queries.weight'].clone()
    merged_vlm_TV_model.load_state_dict(sd)

    #####      Projector      #####
    model_dict = copy.deepcopy(proprio_dict)
    merged_proprio_projector, _ = merge_module(
        model_dict,
        "proprio_projector",
        algo_name=algo_name[1],
        llm_dim=llm_dim
    )








    #####      Action Head      #####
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

    share_layer_num = 24 - action_head_layer_num

    assert len(merged_tasks) == 2, "Block-wise old/new update currently expects exactly two tasks."

    old_task = merged_tasks[0]
    new_task = merged_tasks[1]

    merged_action_head_shared, block_similarity, block_alpha = blockwise_update_action_head_shared(
        old_action_head=ah_shared_dict[old_task],
        new_action_head=ah_shared_dict[new_task],
        share_layer_num=share_layer_num,
        use_similarity_as_new_weight=True,
    )

    merged_action_head = build_moe_action_head_from_split(
        shared_weight_model=merged_action_head_shared,
        expert_state_dicts=ah_expert_dict,
        full_expert_models_dict=head_dict,
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
    )


    #####      Save Model      #####
    len_model_dict = len(model_dict) if "_pretrained_" not in model_dict else len(model_dict) - 1
    savename = f"merge_{len_model_dict}_{dataset_name}"

    savepath = Path(os.path.join(save_dir, savename))

    source_prototype_path = Path("/prototype.pt")

    if source_prototype_path.exists():

        os.makedirs(savepath, exist_ok=True)
        target_prototype_path = savepath / "prototype.pt"

        shutil.copy2(source_prototype_path, target_prototype_path)
        print(f"Prototype.pt copied: {source_prototype_path} -> {target_prototype_path}")
    else:
        print(f"Source prototype.pt not found, skipping copy: {source_prototype_path}")
    # ==============================================================================
    save(
        merged_vlm_TV_model,
        merged_proprio_projector,
        merged_action_head,
        processor,
        stat,
        merged_tasks,
        savepath,
        tall_masks=tall_masks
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


def save(vla, proprio_projector, action_head, processor, stat, merged_tasks, checkpoint_dir, tall_masks=None):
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
    merged_tasks = ["task0", "task1"]
    algo_name = ["hclvlm", "weighted_average"]
    action_head_layer_num = 1
    k_gate = 8

    merge(
        merged_tasks=merged_tasks,
        algo_name=algo_name,
        k_gate=k_gate,
        action_head_layer_num=action_head_layer_num,
        dataset_name="spatial",
    )
