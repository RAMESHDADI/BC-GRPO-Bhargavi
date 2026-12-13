import numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8   # real bf16 only (not T4)
AMP = torch.bfloat16 if BF16 else None          # T5 overflows in fp16, so a T4 trains in fp32
print("torch", torch.__version__, "| transformers", transformers.__version__, "| device", DEV,
      torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| bf16", BF16)
if DEV != "cuda":
    print("WARNING: no GPU. Paper B needs a GPU: Settings > Accelerator > GPU T4 x2, Internet ON.")
