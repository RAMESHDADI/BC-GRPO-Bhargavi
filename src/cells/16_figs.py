# ======================= Figures and the human-evaluation sheet =======================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = f"{RESULTS}/figures"; os.makedirs(FIG, exist_ok=True)
COL = {"sft": "#8a8a8a", "bc_grpo": "#2a6f97", "fixed": "#d98c1f", "tokens": "#9b59b6", "noNLI": "#5b8c5a",
       "lead": "#bbbbbb", "sft_fit": "#555555", "sft_cap": "#000000", "bart-large-cnn": "#c0392b"}

# Fig 1: fidelity vs true bits (mean per level), budgets as dotted lines
Sm = S.reset_index()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for s, g in Sm.groupby("system"):
    g = g.sort_values("bits")
    ax[0].plot(g.bits, g.sem_src, "o-", ms=3, label=s, color=COL.get(s))
    ax[1].plot(g.bits, g.nli, "o-", ms=3, label=s, color=COL.get(s))
for a_, yl in zip(ax, ["SBERT similarity to source", "NLI faithfulness"]):
    for L in CFG["levels"]:
        a_.axvline(BUD[L], color="grey", ls=":", lw=0.7)
    a_.set_xscale("log"); a_.set_xlabel("transmitted bits (stream S1)"); a_.set_ylabel(yl)
ax[1].legend(fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(f"{FIG}/fig_pareto.png", dpi=300); plt.close(fig)

# Fig 2: budget adherence by level
fig, ax = plt.subplots(figsize=(4.5, 2.8))
sysl = [s for s in Sm.system.unique()]; w = 0.8 / len(sysl)
for k, s in enumerate(sysl):
    g = Sm[Sm.system == s].sort_values("level")
    ax.bar(np.arange(len(g)) + k * w, 100 * g.within_budget, w, label=s, color=COL.get(s))
ax.set_xticks(np.arange(len(CFG["levels"])) + 0.4 - w / 2, CFG["levels"]); ax.set_ylim(0, 100)
ax.set_xlabel("length level (tokens)"); ax.set_ylabel("outputs within budget (%)"); ax.legend(fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_adherence.png", dpi=300); plt.close(fig)

# Fig 3: training dynamics of the proposed run (reward, bits, lambda)
TLd = pd.read_csv(f"{RESULTS}/training_curves.csv")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for s, g in TLd.groupby("run"):
    sm = g.set_index("step")
    ax[0].plot(sm.fid.rolling(20, 1).mean(), label=s, color=COL.get(s, None), lw=1)
    ax[1].plot(sm.adherence.rolling(20, 1).mean(), color=COL.get(s, None), lw=1)
gb = TLd[TLd.run == "bc_grpo"].set_index("step")
for c in [c for c in gb.columns if c.startswith("lambda_")]:
    ax[2].plot(gb[c], lw=1, label=c.replace("lambda_", "L"))
ax[0].set_ylabel("fidelity reward"); ax[1].set_ylabel("within budget (share)"); ax[2].set_ylabel("lambda (BC-GRPO)")
for a_ in ax: a_.set_xlabel("step")
ax[0].legend(fontsize=6); ax[2].legend(fontsize=6); fig.tight_layout()
fig.savefig(f"{FIG}/fig_training.png", dpi=300); plt.close(fig)

# Human evaluation: blinded sheet, 100 documents at level 64, four systems
HE = f"{RESULTS}/human_eval"; os.makedirs(HE, exist_ok=True)
if not os.path.exists(f"{HE}/sheet.csv"):
    he_sys = [s for s in ["sft_cap", "bc_grpo", "sft_fit", "bart-large-cnn"] if s in P.system.unique()]
    Q_ = P[(P.level == 64) & (P.system.isin(he_sys))]
    ids = sorted(Q_.i.unique()); random.Random(0).shuffle(ids); ids = ids[:100]
    rows_, key_, rng = [], [], random.Random(1)
    for i in ids:
        g = Q_[Q_.i == i].sample(frac=1, random_state=rng.randint(0, 10 ** 6))
        for slot, (_, r) in enumerate(g.iterrows()):
            uid = f"{i}-{slot}"
            rows_.append({"uid": uid, "doc_id": i, "source": test_rows[i]["doc"], "compressed": r.text,
                          "informativeness": "", "faithfulness": "", "fluency": "", "conciseness": ""})
            key_.append({"uid": uid, "system": r.system})
    pd.DataFrame(rows_).to_csv(f"{HE}/sheet.csv", index=False)
    pd.DataFrame(key_).to_csv(f"{HE}/KEY_do_not_share.csv", index=False)
print("figures ->", FIG, "| human-evaluation sheet ->", HE)
