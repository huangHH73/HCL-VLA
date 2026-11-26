import os
import subprocess
from pathlib import Path

# ==========================================================
# ROOT
# ==========================================================
ROOT = "/path/to/HCL-VLA"

PYTHON = "python"
TORCHRUN = "torchrun"

# ==========================================================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ==========================================================
PRETRAINED_VLM_CHECKPOINT = f"{ROOT}/pretrained_models/Pretrained-VLM"
VLM_PATH = "pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b"
CONFIG_FILE_PATH = "pretrained_models/configs"

# ==========================================================
DATASET = "spatial"   # spatial / goal / object / 10

# ==========================================================
RUN_ROOT_DIR = f"{ROOT}/outputs_finetune"

# ==========================================================
MODEL_MERGING_DIR = f"{ROOT}/model_merge"
MERGE_OUTPUT_DIR = f"{MODEL_MERGING_DIR}/outputs_spatial"

# ==========================================================
START_TASK = 0
END_TASK = 9

# ==========================================================
MAX_STEPS = 5005
SAVE_FREQ = 5000
RESUME_STEP = 5000

BATCH_SIZE = 4
GRAD_ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-4
LORA_RANK = 64
NUM_STEPS_BEFORE_DECAY = 200000

# ==========================================================
USE_FILM = False
NUM_IMAGES_IN_INPUT = 2
USE_PROPRIO = True
USE_LORA = True
USE_FZ = False
USE_MINIVLM = True
IMAGE_AUG = True
SAVE_LATEST_CHECKPOINT_ONLY = False
MERGE_LORA_DURING_TRAINING = True

# ==========================================================
PER_TASK_STEPS = 500

ALGO_VLM = "hclvlm"
ALGO_OTHER = "weighted_average"


ACTION_HEAD_LAYER_NUM = 2

NUM_TRIAL = 50

S_BATCH_SIZE = 2
S_GRAD_ACCUMULATION_STEPS = 8
S_LEARNING_RATE = 2e-4

REPLAY_RATIO = 0.2

GATE_HIDDEN_DIM = 512
GATE_CLIP_VALUE = 1.0

OLD_TASK_SAMPLE_WEIGHT = 1.0
CURRENT_TASK_WEIGHT_ALPHA = 1.0

USE_L1_REGRESSION = True


# ==========================================================
def run_cmd(cmd, env=None, cwd=None):
    print("\n" + "=" * 120)
    print("RUN CMD:")
    print(" ".join(cmd))
    print("=" * 120 + "\n")

    subprocess.run(
        cmd,
        check=True,
        env=env,
        cwd=cwd,
    )


def str_bool(x: bool) -> str:
    return "True" if x else "False"


def task_name(i: int):
    return f"task{i}"


def merged_dir(n: int):
    return f"{MERGE_OUTPUT_DIR}/merge_{n}_{DATASET}"


def eval_tasks_upto(cur_idx: int):
    return ",".join([task_name(i) for i in range(cur_idx + 1)])


def make_env():
    env = os.environ.copy()

    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}"
    env["PYTHONPATH"] = f"{ROOT}/LIBERO:{env.get('PYTHONPATH', '')}"

    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    return env


# ==========================================================
def get_dataset_cfg(dataset: str):

    if dataset == "spatial":
        return {
            "task_suite_name": "libero_spatial",
            "data_root_dir": "data/libero_split/libero_spatial",
            "task_prefix": "libero_spatial_no_noops_task",
            "nonzero_layer_keys_path": f"{ROOT}/different_keys_spatial.pt",
        }

    elif dataset == "goal":
        return {
            "task_suite_name": "libero_goal",
            "data_root_dir": "data/libero_split/libero_goal",
            "task_prefix": "libero_goal_no_noops_task",
            "nonzero_layer_keys_path": f"{ROOT}/different_keys_goal.pt",
        }

    elif dataset == "object":
        return {
            "task_suite_name": "libero_object",
            "data_root_dir": "data/libero_split/libero_object",
            "task_prefix": "libero_object_no_noops_task",
            "nonzero_layer_keys_path": f"{ROOT}/different_keys_object.pt",
        }

    elif dataset == "10":
        return {
            "task_suite_name": "libero_10",
            "data_root_dir": "data/libero_split/libero_10",
            "task_prefix": "libero_10_no_noops_task",
            "nonzero_layer_keys_path": f"{ROOT}/different_keys_10.pt",
        }

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


# ==========================================================
def continual_finetune(task_id, dataset_cfg):

    dataset_name = f"{dataset_cfg['task_prefix']}{task_id}"

    common_args = [
        "--vlm_path", VLM_PATH,
        "--config_file_path", CONFIG_FILE_PATH,
        "--data_root_dir", dataset_cfg["data_root_dir"],
        "--run_root_dir", RUN_ROOT_DIR,
        "--use_film", str_bool(USE_FILM),
        "--num_images_in_input", str(NUM_IMAGES_IN_INPUT),
        "--use_proprio", str_bool(USE_PROPRIO),
        "--use_lora", str_bool(USE_LORA),
        "--use_fz", str_bool(USE_FZ),
        "--use_minivlm", str_bool(USE_MINIVLM),
        "--image_aug", str_bool(IMAGE_AUG),
        "--num_steps_before_decay", str(NUM_STEPS_BEFORE_DECAY),
        "--max_steps", str(MAX_STEPS),
        "--save_freq", str(SAVE_FREQ),
        "--save_latest_checkpoint_only", str_bool(SAVE_LATEST_CHECKPOINT_ONLY),
        "--merge_lora_during_training", str_bool(MERGE_LORA_DURING_TRAINING),
        "--batch_size", str(BATCH_SIZE),
        "--grad_accumulation_steps", str(GRAD_ACCUMULATION_STEPS),
        "--learning_rate", str(LEARNING_RATE),
        "--lora_rank", str(LORA_RANK),
    ]

    # ======================================================
    if task_id == 0:

        cmd = [
            TORCHRUN,
            "--standalone",
            "--nnodes", "1",
            "--nproc-per-node", "1",
            "finetune.py",
            *common_args,
            "--dataset_name", dataset_name,
            "--task_id", str(task_id),
        ]

    # ======================================================
    else:

        prev_task_id = task_id - 1

        if task_id == 1:
            # No merged+Replay checkpoint exists before task1.
            prev_ckpt_dir = (
                f"{RUN_ROOT_DIR}/task{prev_task_id}--{RESUME_STEP}_chkpt"
            )
            replay_resume_args = []
        else:
            # From task2 onward, initialize exactly like replay evaluation:
            # base + S(previous-task text) * merged delta, plus the
            # text-selected Action Head expert from the previous merge.
            prev_ckpt_dir = merged_dir(task_id)
            replay_resume_args = [
                "--resume_from_replay", "True",
                "--replay_merged_checkpoint", prev_ckpt_dir,
                "--replay_source_task", task_name(prev_task_id),
                "--pretrained_vlm_checkpoint", PRETRAINED_VLM_CHECKPOINT,
                "--nonzero_layer_keys_path", dataset_cfg["nonzero_layer_keys_path"],
                "--action_head_layer_num", str(ACTION_HEAD_LAYER_NUM),
                "--k_gate", "8",
                "--gate_hidden_dim", str(GATE_HIDDEN_DIM),
                "--gate_clip_value", str(GATE_CLIP_VALUE),
            ]

        if not Path(prev_ckpt_dir).exists():
            raise FileNotFoundError(
                f"Previous checkpoint not found:\n{prev_ckpt_dir}"
            )

        cmd = [
            TORCHRUN,
            "--standalone",
            "--nnodes", "1",
            "--nproc-per-node", "1",
            "finetune_continual.py",
            *common_args,
            "--dataset_name", dataset_name,
            "--task_id", str(task_id),
            "--resume", "True",
            "--resume_step", str(RESUME_STEP),
            "--resum_vla_path", prev_ckpt_dir,
            *replay_resume_args,
        ]

    run_cmd(
        cmd,
        env=make_env(),
        cwd=ROOT,
    )


# ==========================================================
def merge_first():

    cmd = [
        PYTHON,
        f"{MODEL_MERGING_DIR}/run_merge_first.py",

        "--task_a", task_name(0),
        "--task_b", task_name(1),

        "--dataset", DATASET,
        "--save_dir", MERGE_OUTPUT_DIR,

        "--action_head_layer_num", str(ACTION_HEAD_LAYER_NUM),

        "--algo_vlm", ALGO_VLM,
        "--algo_other", ALGO_OTHER,
    ]

    run_cmd(
        cmd,
        env=make_env(),
        cwd=ROOT,
    )


# ==========================================================
def merge_incremental(cur_task_idx):

    prev_ckpt = merged_dir(cur_task_idx)

    cmd = [
        PYTHON,
        f"{MODEL_MERGING_DIR}/run_merge_incremental.py",

        "--new_task", task_name(cur_task_idx),

        "--merged_ckpt_dir", prev_ckpt,

        "--dataset", DATASET,
        "--save_dir", MERGE_OUTPUT_DIR,

        "--action_head_layer_num", str(ACTION_HEAD_LAYER_NUM),

        "--algo_vlm", ALGO_VLM,
        "--algo_other", ALGO_OTHER,
    ]

    run_cmd(
        cmd,
        env=make_env(),
        cwd=ROOT,
    )


# ==========================================================
def train_stage(cur_task_idx, dataset_cfg):

    n_tasks = cur_task_idx + 1

    train_steps = n_tasks * PER_TASK_STEPS

    ckpt_dir = merged_dir(n_tasks)

    task2idx_path = f"{ckpt_dir}/task2idx.pt"

    old_task_count = cur_task_idx

    current_task_sample_weight = max(
        1.0,
        CURRENT_TASK_WEIGHT_ALPHA * old_task_count
    )

    cmd = [
        TORCHRUN,
        "--standalone",
        "--nnodes", "1",
        "--nproc-per-node", "1",

        "train_replay.py",

        "--pretrained_vlm_checkpoint",
        PRETRAINED_VLM_CHECKPOINT,

        "--shared_checkpoint_dir",
        ckpt_dir,

        "--task2idx_path",
        task2idx_path,

        "--config_file_path",
        CONFIG_FILE_PATH,

        "--nonzero_layer_keys_path",
        dataset_cfg["nonzero_layer_keys_path"],

        "--vlm_path",
        VLM_PATH,

        "--data_root_dir",
        dataset_cfg["data_root_dir"],

        "--task_suite_name",
        dataset_cfg["task_suite_name"],

        "--current_task_name",
        task_name(cur_task_idx),

        "--replay_ratio",
        str(REPLAY_RATIO),

        "--train_steps",
        str(train_steps),

        "--batch_size",
        str(S_BATCH_SIZE),

        "--grad_accumulation_steps",
        str(S_GRAD_ACCUMULATION_STEPS),

        "--learning_rate",
        str(S_LEARNING_RATE),

        "--gate_hidden_dim",
        str(GATE_HIDDEN_DIM),

        "--gate_clip_value",
        str(GATE_CLIP_VALUE),

        "--current_task_sample_weight",
        str(current_task_sample_weight),

        "--old_task_sample_weight",
        str(OLD_TASK_SAMPLE_WEIGHT),

        "--use_minivlm",
        str_bool(USE_MINIVLM),

        "--action_head_layer_num",
        str(ACTION_HEAD_LAYER_NUM),

        "--num_images_in_input",
        str(NUM_IMAGES_IN_INPUT),

        "--use_proprio",
        str_bool(USE_PROPRIO),

        "--use_l1_regression",
        str_bool(USE_L1_REGRESSION),
    ]

    run_cmd(
        cmd,
        env=make_env(),
        cwd=ROOT,
    )


# ==========================================================
def eval_stage(cur_task_idx, dataset_cfg):

    n_tasks = cur_task_idx + 1

    ckpt_dir = merged_dir(n_tasks)

    cmd = [
        PYTHON,
        "experiments/robot/libero/run_libero_eval_replay.py",

        "--num_images_in_input",
        str(NUM_IMAGES_IN_INPUT),

        "--pretrained_checkpoint",
        ckpt_dir,

        "--task_suite_name",
        dataset_cfg["task_suite_name"],

        "--load_moe",
        "True",

        "--pretrained_vlm_checkpoint",
        PRETRAINED_VLM_CHECKPOINT,

        "--nonzero_layer_keys_path",
        dataset_cfg["nonzero_layer_keys_path"],

        "--action_head_layer_num",
        str(ACTION_HEAD_LAYER_NUM),

        "--num_trials_per_task",
        str(NUM_TRIAL),

        "--eval_tasks",
        eval_tasks_upto(cur_task_idx),

        "--gate_clip_value",
        str(GATE_CLIP_VALUE),
    ]

    run_cmd(
        cmd,
        env=make_env(),
        cwd=ROOT,
    )


# ==========================================================
def main():

    dataset_cfg = get_dataset_cfg(DATASET)

    Path(RUN_ROOT_DIR).mkdir(
        parents=True,
        exist_ok=True,
    )

    Path(MERGE_OUTPUT_DIR).mkdir(
        parents=True,
        exist_ok=True,
    )

    # ======================================================
    print("\n" + "=" * 120)
    print("[STAGE] task0 finetune")
    print("=" * 120)

    continual_finetune(0, dataset_cfg)

    # ======================================================
    for task_id in range(1, END_TASK + 1):

        print("\n" + "=" * 120)
        print(f"[STAGE] continual finetune task{task_id}")
        print("=" * 120)

        continual_finetune(task_id, dataset_cfg)

        # ==================================================
        print("\n" + "=" * 120)
        print(f"[STAGE] merge task{task_id}")
        print("=" * 120)

        if task_id == 1:
            merge_first()
        else:
            merge_incremental(task_id)

        # ==================================================
        print("\n" + "=" * 120)
        print(f"[STAGE] replay/S task{task_id}")
        print("=" * 120)

        train_stage(task_id, dataset_cfg)

        # ==================================================
        print("\n" + "=" * 120)
        print(f"[STAGE] eval task{task_id}")
        print("=" * 120)

        eval_stage(task_id, dataset_cfg)

    print("\n" + "=" * 120)
    print("[INFO] ALL TASKS FINISHED")
    print("=" * 120)


if __name__ == "__main__":
    main()
