import json, sys, re
nb = json.load(open("BC_GRPO_PaperB_Kaggle_v4.ipynb"))
STOP_AT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = ["import os; os.environ['PAPER_A_RUNS']='/tmp/fakein'", "display = print"]
for c in nb["cells"]:
    if c["cell_type"] != "code": continue
    s = "".join(c["source"])
    if s.startswith("%pip"): continue
    s = s.replace('@register_cell_magic\n', '').replace('if DEV == "cpu":', 'if False:')
    if 'MODE = "FULL"' in s:
        s = s.replace('MODE = "FULL"', 'MODE = "QUICK"')
        s = s.replace('DATASET, CROSS_DOMAIN = "cnn_dailymail", "xsum"', 'DATASET = CROSS_DOMAIN = "jsonl:/tmp/tc_tiny/toy.jsonl"')
        s = s.replace('NLI_MODEL = "cross-encoder/nli-deberta-v3-small"', 'NLI_MODEL = "/tmp/tc_tiny/nli"')
        s = s.replace('FLU_MODEL = "gpt2"', 'FLU_MODEL = "/tmp/tc_tiny/gpt2"')
        s = s.replace('}[MODE]', '}[MODE]\nCFG.update(levels=[16, 32], n_calib=6, steps=6, eval_every=3, n_eval=3, n_train=30, Q=2, G=4, n_test=6, n_xd=4, n_link=3, ablations=["fixed", "tokens", "noNLI"], baselines=["lead", "sft_fit"])', 1)
        s = s.replace('max_src=512,', 'max_src=128,').replace('ckpt_every=100', 'ckpt_every=2').replace('mb=8,', 'mb=4,')
        s = s.replace('RUNS_TO_TRAIN = ["bc_grpo"]', 'RUNS_TO_TRAIN = ["bc_grpo"]')
    if s.startswith("# ---- metrics ----"):
        s += "\nbertscore = lambda p, r, **k: np.zeros(len(p))\n"
    if "def bow_cosine" in s:
        s += "\nsbert_cosine = lambda a, b, *x, **k: bow_cosine(a, b)\n"
        if STOP_AT:
            s += f"\n_hl_calls = [0]\ndef hours_left():\n    _hl_calls[0] += 1\n    return 0.0 if _hl_calls[0] == {STOP_AT} else 99\n"
    m = re.match(r"%%stage (\S+)\n", s)
    if m:
        body = s[m.end():]
        s = ("if not STOPPED:\n    try:\n" + "\n".join("        " + l for l in body.split("\n")) +
             f"\n    except StopSession as e:\n        STOPPED = str(e); print('STOPPED in {m.group(1)}:', e)\n")
    out.append(s)
open("/tmp/nbB_test.py", "w").write("\n\n".join(out))
