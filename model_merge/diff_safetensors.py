from pathlib import Path
import torch
from safetensors.torch import load_file
from tqdm import tqdm

FILE1 = "/path/to/first/model.safetensors"
FILE2 = "/path/to/second/model.safetensors"
OUTPUT_PT = "different_keys.pt"

RTOL = 1e-3
ATOL = 1e-5

def load_safetensors(file_path):
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix != ".safetensors":
        raise ValueError(f"Not a safetensors file: {file_path}")
    print(f"Loading: {file_path}")
    state_dict = load_file(file_path, device="cpu")
    print(f"Loaded {len(state_dict)} keys\n")
    return state_dict

def compare_tensors(tensor1, tensor2, rtol, atol):
    if tensor1.shape != tensor2.shape or tensor1.dtype != tensor2.dtype:
        return False
    if not torch.is_floating_point(tensor1) and not torch.is_complex(tensor1):
        return torch.equal(tensor1, tensor2)
    return torch.allclose(tensor1, tensor2, rtol=rtol, atol=atol)

def main():
    sd1 = load_safetensors(FILE1)
    sd2 = load_safetensors(FILE2)
    
    common_keys = set(sd1.keys()) & set(sd2.keys())
    different_keys = []
    
    print(f"Comparing {len(common_keys)} common keys...")
    for key in tqdm(sorted(common_keys)):
        if "action_queries" in key:
            continue
        if not compare_tensors(sd1[key], sd2[key], RTOL, ATOL):
            different_keys.append(key)
    
    print(f"\nFound {len(different_keys)} different keys (excluding action_queries)")
    
    torch.save(different_keys, OUTPUT_PT)
    print(f"Saved different keys to {OUTPUT_PT}")

if __name__ == "__main__":
    main()
