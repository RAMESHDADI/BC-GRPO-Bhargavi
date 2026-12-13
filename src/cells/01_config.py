# ============================== CONFIGURATION ==============================
# Edit this cell only. Everything else runs as is.
import os, time, json, math, random, shutil, glob, copy, warnings
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

MODE = "FULL"           # "QUICK": whole pipeline in one session on small numbers (checks everything works)
                        # "FULL" : paper-scale, about 3 sessions; every stage resumes by itself

ON_KAGGLE = os.path.exists("/kaggle/working")
WORK = "/kaggle/working" if ON_KAGGLE else os.path.abspath("workB")
RUNS = f"{WORK}/runs"
INPUT_ROOT = "/kaggle/input" if ON_KAGGLE else os.environ.get("PAPER_A_RUNS", "work/runs")

DATASET, CROSS_DOMAIN = "cnn_dailymail", "xsum"
SEM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
FLU_MODEL = "gpt2"
SEED = 42
SESSION_HOURS = 11.3    # stop gracefully before Kaggle's 12-h limit

CFG = {
    "QUICK": dict(levels=[16, 32, 64, 128], gamma=0.8, n_calib=60, steps=60, eval_every=30, n_eval=16,
                  n_train=2000, Q=4, G=8, n_test=100, n_xd=50, n_link=40, seeds_extra=[],
                  ablations=["fixed", "tokens"], baselines=["lead", "sft_fit"]),
    "FULL":  dict(levels=[16, 32, 64, 128], gamma=0.8, n_calib=300, steps=400, eval_every=100, n_eval=64,
                  n_train=20000, Q=4, G=8, n_test=1000, n_xd=500, n_link=300, seeds_extra=[],
                  ablations=["fixed", "tokens", "noNLI"],
                  baselines=["lead", "sft_fit", "hf:facebook/bart-large-cnn"]),
}[MODE]
# GRPO hyper-parameters (shared by every run; the ablations change one thing each)
GRPO = dict(lr=1e-5, beta=0.02, clip=0.2, mb=4, temperature=1.0, top_p=1.0, max_src=512,
            lambda_init=2.0, lambda_lr=0.2, lambda_max=10.0, fixed_penalty=1.0, adherence_target=0.9,
            band_low=0.8,   # v3: decoding keeps every summary between 0.8 and 1.0 of its budget in tokens
            w_sem=1.0, w_nli=1.0, w_flu=0.3, w_rouge=0.0, ppl_max=1000.0, ckpt_every=100)
# Each run = (name, changes to the defaults). The proposed method is "bc_grpo".
RUN_SPECS = {"bc_grpo": {},                                    # Lagrangian constraint on TRUE bits
             "fixed":   {"constraint": "fixed"},               # constant over-budget penalty, no multiplier
             "tokens":  {"rate_signal": "tokens"},             # budget in T5 tokens instead of coded bits
             "noNLI":   {"w_nli": 0.0},                        # no faithfulness reward
             "noKL":    {"beta": 0.0}}                         # no KL anchor to the SFT model
RUNS_TO_TRAIN = ["bc_grpo"] + CFG["ablations"] + [f"bc_grpo_s{s}" for s in CFG["seeds_extra"]]

TAG = "_full" if MODE == "FULL" else "_quick"
VER = "v4_"             # v4: decoding window calibrated on capped SFT outputs; stronger, faster multiplier
RESULTS = f"{WORK}/results_B{TAG}_v4"
os.makedirs(RUNS, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------- find the Paper A models
def show_inputs(root, depth=4, limit=60):
    """Print what is attached, so a missing model can be diagnosed."""
    print(f"Contents of {root} (first {depth} levels):"); n = 0
    for dp, dn, fn in os.walk(root, followlinks=True):
        lvl = dp[len(root):].count(os.sep)
        if lvl >= depth:
            dn[:] = []; continue
        print("  " * lvl + os.path.basename(dp) + "/", f"({len(fn)} files)")
        n += 1
        if n >= limit:
            print("  ..."); break

def find_models(root):
    """Paper A folders, recognised by content: the sketcher is a T5 model, the coder a causal LM whose tokenizer
    has the <|sketch|> token. Exact Paper A names (A_sketcher, A_coder_full) win; checkpoints are skipped."""
    sk, cd = [], []
    for f in glob.glob(f"{root}/**/config.json", recursive=True):
        d = os.path.dirname(f); name = os.path.basename(d)
        if name.endswith("_ckpt") or not glob.glob(f"{d}/*.safetensors") + glob.glob(f"{d}/*.bin"):
            continue
        try:
            mt = json.load(open(f)).get("model_type", "")
        except Exception:
            continue
        tj = f"{d}/tokenizer.json"
        has_sk = os.path.exists(tj) and "<|sketch|>" in open(tj, encoding="utf-8", errors="ignore").read()
        if mt == "t5" or os.path.exists(f"{d}/sketcher_config.json"):
            sk.append(d)
        elif has_sk or os.path.exists(f"{d}/coder_config.json"):
            cd.append(d)
    rank_sk = lambda d: (os.path.basename(d) != "A_sketcher", not os.path.exists(f"{d}/sketcher_config.json"), d)
    rank_cd = lambda d: (os.path.basename(d) != "A_coder_full", "gpt2" in d or "135M" in d,
                         os.path.basename(d) != "A_coder", d)
    return (sorted(sk, key=rank_sk)[0] if sk else None), (sorted(cd, key=rank_cd)[0] if cd else None)

SKETCHER, CODER = find_models(INPUT_ROOT)
print("Paper A sketcher:", SKETCHER); print("Paper A coder   :", CODER)
if not (SKETCHER and CODER):
    show_inputs(INPUT_ROOT)
    raise SystemExit("Paper A models NOT found (see the listing above). In the right panel: Add Input -> "
                     "Your Work -> Notebooks -> your SketchCodec (Paper A) notebook -> choose the LAST version that "
                     "finished (the one that made sketchcodec_results_full.zip). Then Save & Run All again.")
if os.path.basename(CODER) != "A_coder_full":
    print("NOTE: the coder used is", CODER, "- expected A_coder_full (the paper's 360M coder).")
if not os.path.exists(f"{CODER}/coder_config.json"):      # older uploads: write the Paper A defaults
    CODER_COPY = f"{RUNS}/A_coder_input"
    if not os.path.exists(CODER_COPY):
        shutil.copytree(CODER, CODER_COPY)
    json.dump({"block": 512, "memory": 256, "max_sketch": 160}, open(f"{CODER_COPY}/coder_config.json", "w"))
    CODER = CODER_COPY

# ---------------------------------------------------------------- resume Paper B progress
if ON_KAGGLE:
    for f in glob.glob(f"{INPUT_ROOT}/**/runs/B_*", recursive=True):
        if not (os.path.basename(f).startswith("B_budgets") or os.path.basename(f).startswith(f"B_{VER}")):
            continue                                   # v1 models are not needed by v2
        dst = f"{RUNS}/{os.path.basename(f)}"
        if not os.path.exists(dst):
            (shutil.copytree if os.path.isdir(f) else shutil.copy)(f, dst); print("resume:", os.path.basename(f))
    for f in glob.glob(f"{INPUT_ROOT}/**/results_B{TAG}_v4", recursive=True):
        shutil.copytree(f, RESULTS, dirs_exist_ok=True); print("resume: results <-", f)
    # v1 outputs of the systems that v2 does not change (SFT and the baselines) are reused as they are
    for f in sorted(glob.glob(f"{INPUT_ROOT}/**/outputs_*.jsonl", recursive=True)):   # any v1 copy: notebook output or dataset
        if "_v4" in f:
            continue
        n = os.path.basename(f)
        if any(n.endswith(f"_{s}.jsonl") for s in ["sft", "lead", "sft_fit"]) or "_hf_" in n:
            if not os.path.exists(f"{RESULTS}/{n}"):
                shutil.copy(f, f"{RESULTS}/{n}"); print("reuse v1:", n)

T_START = time.time()
class StopSession(Exception):
    """Raised on purpose when a session's time is used up."""
STOPPED = None
from IPython.core.magic import register_cell_magic
@register_cell_magic
def stage(line, cell):
    global STOPPED
    if STOPPED:
        print(f"[{line}] skipped: this session already stopped for time"); return
    try:
        exec(compile(cell, f"<stage {line}>", "exec"), get_ipython().user_ns)
    except StopSession as e:
        STOPPED = str(e)
        print("=" * 80, f"\nSESSION STOPPED ON PURPOSE in {line}: {e}\n", "=" * 80, sep="")
def hours_left():
    return SESSION_HOURS - (time.time() - T_START) / 3600
print("MODE", MODE, "| runs to train:", RUNS_TO_TRAIN)
