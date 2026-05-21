import argparse
from merge_merge import merge

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new_task", type=str, required=True)
    parser.add_argument("--merged_ckpt_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="spatial")
    parser.add_argument("--save_dir", type=str, default="outputs")
    parser.add_argument("--k_gate", type=int, default=8)
    parser.add_argument("--action_head_layer_num", type=int, default=1)
    parser.add_argument("--algo_vlm", type=str, default="TATallMask")
    parser.add_argument("--algo_other", type=str, default="weighted_average")
    args = parser.parse_args()

    merge(
        merged_tasks=["merged", args.new_task],
        merged_ckpt_dir=args.merged_ckpt_dir,
        algo_name=[args.algo_vlm, args.algo_other],
        k_gate=args.k_gate,
        action_head_layer_num=args.action_head_layer_num,
        save_dir=args.save_dir,
        dataset_name=args.dataset,
    )

if __name__ == "__main__":
    main()
