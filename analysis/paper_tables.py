"""Recompute the mechanism analyses of the paper (Tables 7, 9, 10 and 11) from the per-output results.

Usage:  python analysis/paper_tables.py            (run from the repository root)
Needs:  pandas, numpy.  Writes results/analysis/*.csv.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = pd.read_csv(os.path.join(ROOT, "results", "cnndm", "per_output_cnndm.csv"))
OUT = os.path.join(ROOT, "results", "analysis")
os.makedirs(OUT, exist_ok=True)
P["bpt"] = P.bits / P.t5_tokens
rng = np.random.default_rng(0)


def boot(d, B=10000):
    """Mean of paired differences d and a two-sided paired-bootstrap p-value."""
    d = np.asarray(d, float)
    bm = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return d.mean(), max(2 * min((bm <= 0).mean(), (bm >= 0).mean()), 1 / B)


# Table 7: further metrics (PPL as median)
M = P.groupby(["system", "level"])[["bits", "within_budget", "budget_use", "rouge1", "rouge2", "rougeL", "bleu", "meteor",
                                    "bertscore", "sem_src", "sem_ref", "nli", "ppl", "ms", "model_MB"]].mean().reset_index()
M = M.merge(P.groupby(["system", "level"]).ppl.median().rename("ppl_median").reset_index())
M.to_csv(os.path.join(OUT, "full_metrics_cnndm.csv"), index=False)

# Table 9: bit saving = length part + wording part (BC-GRPO minus SFT, windowed)
W = P.pivot_table(index=["level", "i"], columns="system", values=["bits", "t5_tokens", "bpt", "budget", "ppl"])
rows = []
for L in [16, 32, 64, 128]:
    w, a, b = W.loc[L], "bc_grpo", "sft_cap"
    r = dict(level=L, tok_cap=w.t5_tokens[b].mean(), tok_bc=w.t5_tokens[a].mean(),
             bpt_cap=w.bpt[b].mean(), bpt_bc=w.bpt[a].mean(), dbits=(w.bits[a] - w.bits[b]).mean(),
             len_part=((w.t5_tokens[a] - w.t5_tokens[b]) * w.bpt[b]).mean(),
             rate_part=(w.t5_tokens[a] * (w.bpt[a] - w.bpt[b])).mean(),
             ppl_median_cap=w.ppl[b].median(), ppl_median_bc=w.ppl[a].median())
    r["dtok"], r["dtok_p"] = boot(w.t5_tokens[a] - w.t5_tokens[b])
    r["dbpt"], r["dbpt_p"] = boot(w.bpt[a] - w.bpt[b])
    r["dlogppl"], r["dlogppl_p"] = boot(np.log(w.ppl[a]) - np.log(w.ppl[b]))
    r["in110_cap"] = (w.bits[b] <= 1.1 * w.budget[b]).mean()
    r["in110_bc"] = (w.bits[a] <= 1.1 * w.budget[a]).mean()
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "bit_saving_decomposition.csv"), index=False)

# Table 10: adherence by document difficulty (thirds of the unconstrained SFT sketch's cost)
dif = P[P.system == "sft"].set_index(["level", "i"]).bits.rename("dif")
Q = P[P.system.isin(["bc_grpo", "sft_cap"])].join(dif, on=["level", "i"])
Q["terc"] = Q.groupby("level").dif.transform(lambda x: pd.qcut(x, 3, labels=["easy", "mid", "hard"]))
T = Q.groupby(["level", "terc", "system"], observed=True).within_budget.mean().unstack().reset_index()
T["p"] = [boot(g.pivot(index="i", columns="system", values="within_budget").pipe(lambda x: x.bc_grpo - x.sft_cap))[1]
          for _, g in Q.groupby(["level", "terc"], observed=True)]
T.to_csv(os.path.join(OUT, "difficulty_terciles.csv"), index=False)

# Table 11: size of the overshoots
ov = P[P.within_budget == 0].assign(ex=lambda d: d.overflow_bits / d.budget)
O = ov.groupby(["system", "level"]).ex.agg(n="count", median="median", le5=lambda x: (x <= .05).mean(),
                                            le10=lambda x: (x <= .10).mean()).reset_index()
O.to_csv(os.path.join(OUT, "overshoot.csv"), index=False)
print(pd.DataFrame(rows).round(3).T)
print(T.round(3))
