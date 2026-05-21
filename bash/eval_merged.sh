export PYTHONPATH=/path/to/HCL-VLA:$PYTHONPATH
export PYTHONPATH=/path/to/LIBERO:$PYTHONPATH

num_trial=50
ckpt=/path/to/ckpt


python experiments/robot/libero/run_libero_eval_replay.py \
  --num_images_in_input 2 \
  --pretrained_checkpoint $ckpt \
  --task_suite_name "libero_spatial" \
  --load_moe True \
  --pretrained_vlm_checkpoint /pretrained_models/Pretrained-VLM \
  --k_gate 8 \
  --nonzero_layer_keys_path /different_keys.pt \
  --action_head_layer_num 2 \
  --num_trials_per_task $num_trial \
  --eval_tasks "task1,task2,task3"

