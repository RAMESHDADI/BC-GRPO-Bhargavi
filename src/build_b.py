import sys, nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code
sys.path.insert(0, "/home/claude/nb")
import importlib.util
spec = importlib.util.spec_from_file_location("bA", "/home/claude/nb/build.py")
src_a = open("/home/claude/nb/build.py").read().split("md = new_markdown_cell")[0]
exec(src_a)                                   # gives module(name): the library code used by Paper A
C = "/home/claude/nbB/cells"
cell = lambda f: open(f"{C}/{f}").read()
cells = [
md("""# BC-GRPO v4: budget-constrained reinforcement learning for semantic text compression (Paper B)

**Objective 2** of the PhD: an RL framework that optimises compression efficiency while preserving semantic fidelity.
The Paper A sketcher (flan-t5-base) is the policy. It is trained with **budget-conditioned constrained GRPO**:
for each length level it must keep the sketch inside a **budget of transmitted bits, measured exactly by the Paper A
coder (stream S1)**, while maximising semantic similarity, NLI faithfulness and fluency. One Lagrange multiplier per
level adapts the penalty automatically.

### Before you run
1. **Add Input → Your Work → Notebooks →** your finished **SketchCodec (Paper A)** run. It must contain
   `runs/A_sketcher` and `runs/A_coder_full`. They are found automatically.
2. Settings: Accelerator **GPU T4 x2** (one GPU is used) · Internet **On**.
3. **Save Version → Save & Run All (Commit)**. Do not run cells in the editor: it uses the same GPU quota.

### v4 (this version) = v3 + two corrections
v1 and v2 met the bit budgets but their selected models wrote ~100-bit summaries at levels 16, 32 and 64: the
reward gave no reason to use the budget, and v2's extra multiplier oscillated. v3 makes length a property of
decoding: each level has a **token window** (minimum 0.8 x, maximum 1.0 x the budget converted to tokens with the
SFT model's own bits per token), used in training and at test time. Reinforcement learning then improves **what is
said within the window**, and the Lagrange multiplier keeps the **true coded bits** under budget, since bits per
token vary with content. Each training step uses one level. A new baseline, **sft_cap**, decodes the unchanged SFT
model inside the same window, so the comparison isolates what RL adds. 400 steps per run.

v3 kept the length right but its summaries started 7-13% over the bit budget and the multiplier grew too slowly
(0.5 -> 0.7 in 400 steps), so adherence stayed near 35%. v4 (1) calibrates the window once on capped SFT outputs so
that their median lands at 0.95 B, and (2) starts the multiplier at 2.0 with a 10x faster dual step and a 2x policy
learning rate.

### Inputs and sessions
Attach **two inputs**: the **Paper A** notebook and your **finished v1 Paper B run** (the one that made
`bcgrpo_results_full.zip`). The v2 run is not needed. v2 reuses the v1 budgets and the v1 outputs of SFT, lead, sft_fit and BART, so only the
four RL models are trained and scored again. About **1–2 sessions**: when a session prints SESSION STOPPED ON PURPOSE,
make a new version, keep both inputs, **add this version's output as a third input**, and Save & Run All. When the last
cell prints `bcgrpo_results_full_v4.zip`, send me that file.

| Stage | What | Rough T4 time |
|---|---|---|
| B1 | budgets: reused from v1 | 0 |
| B2 | BC-GRPO v4 + 3 ablations, 400 steps each | ~1.8 h each |
| B3 | benchmark: 5 new systems (incl. sft_cap) + scoring of all 9 | ~4.5 h |
| link | effect on the Paper A lossless layer | ~0.3 h |

Set `MODE = "QUICK"` first if you want a 1-2 hour check that everything works.
"""),
code('%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate sentencepiece rouge_score sacrebleu nltk bert_score sentence-transformers tabulate'),
md("## 1. Configuration"), code(cell("01_config.py")), code(cell("02_env.py")),
md("## 2. Library code (same as Paper A)\nArithmetic coder, data loading, metrics, generation helpers and the `SketchCoder`. Nothing to edit."),
code("# ---- arithmetic coder ----\n" + module("arith")), code("# ---- data ----\n" + module("data")),
code("# ---- metrics ----\n" + module("metrics")), code("# ---- seq2seq helpers ----\n" + module("seq2seq")),
code("# ---- SketchCoder ----\n" + module("lm_coder")),
md("## 3. Rewards\nFidelity F = 1.0·SBERT(source) + 1.0·NLI faithfulness + 0.3·fluency, plus penalties for empty or repetitive output. Rate = **true bits of stream S1** under the Paper A coder (no 160-token cap, so over-long sketches cannot hide bits)."),
code(cell("10_rewards.py")),
md("## 4. Stage B1 — calibrated budgets\nB_k = 0.8 × median rate of the SFT sketcher at level k: the same service in 20% fewer transmitted bits."),
code("%%stage B1\n" + cell("11_B1.py")),
md("## 5. BC-GRPO trainer\nGroup-relative advantages (G = 8 samples per document), clipped policy-gradient loss, KL anchor to the SFT model, per-level Lagrange multipliers updated by dual ascent. Model selection: best validation fidelity among checkpoints that keep ≥ 90% of outputs within budget."),
code(cell("12_grpo.py")),
md("## 6. Stage B2 — train BC-GRPO and the ablations\n`bc_grpo` (proposed) · `fixed` (constant penalty instead of the multiplier) · `tokens` (budget in T5 tokens, the usual proxy, instead of coded bits) · `noNLI` (no faithfulness reward)."),
code("%%stage B2\n" + cell("13_B2.py")),
md("## 7. Stage B3 — matched-budget benchmark\nSystems: SFT sketcher, BC-GRPO, the ablations, **lead** (source prefix cut to the budget), **sft_fit** (SFT output cut to the budget) and BART-large-CNN. Metrics: ROUGE-1/2/L, BLEU, METEOR, BERTScore, SBERT to source and reference, NLI faithfulness, perplexity, true bits, budget adherence, overflow, latency. Paired bootstrap against SFT and against BC-GRPO. XSum: unseen domain, no retraining."),
code("%%stage B3\n" + cell("14_B3.py")),
md("## 8. Link to Paper A — does a cheaper sketch hurt the lossless layer?\nFor SFT and BC-GRPO sketches: L(C), L(D|C), the price of scalability Δ, the recovery rate and the saving over simulcast."),
code("%%stage link\n" + cell("15_link.py")),
md("## 9. Figures and human-evaluation sheet"),
code("%%stage figs\n" + cell("16_figs.py")),
md("## 10. Save results"), code(cell("17_final.py")),
]
nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(cells), "cells")
