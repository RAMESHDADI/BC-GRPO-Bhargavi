for _name in RUNS_TO_TRAIN:
    train_grpo(_name)
TL = []
for _name in RUNS_TO_TRAIN:
    for l in open(f"{RUNS}/B_{VER}{_name}/train_log.jsonl"):
        r = json.loads(l)
        if "eval" not in r:
            TL.append({"run": _name, **{k: v for k, v in r.items() if k not in ("lambda", "mu")},
                       **{f"lambda_{k}": v for k, v in r["lambda"].items()},
                       })
pd.DataFrame(TL).to_csv(f"{RESULTS}/training_curves.csv", index=False)
print("training finished for:", RUNS_TO_TRAIN)
