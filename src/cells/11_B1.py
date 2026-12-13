# Calibrated budgets: B_k = gamma * median rate of the SFT sketcher at level k on validation documents.
# gamma = 0.8 asks the RL policy for the same service in 20% fewer transmitted bits.
def calibrate(rate_signal, out):
    if os.path.exists(out):
        print("B1: found", out); return json.load(open(out))
    if DEV == "cpu":
        raise StopSession("B1 needs a GPU")
    model = AutoModelForSeq2SeqLM.from_pretrained(SKETCHER).to(DEV).eval()
    rows = load_corpus(DATASET, "validation", CFG["n_calib"], seed=1)
    res = {"rate_signal": rate_signal, "gamma": CFG["gamma"], "n_docs": len(rows), "levels": {}}
    for L in CFG["levels"]:
        outs = [g[0] for g in generate(model, SK_TOK, [r["doc"] for r in rows], L, GRPO["max_src"], num_beams=4)]
        r = true_bits(outs)[0] if rate_signal == "bits" else t5_tokens(outs)
        res["levels"][str(L)] = {"sft_median": float(np.median(r)), "sft_mean": float(r.mean()),
                                 "budget": float(CFG["gamma"] * np.median(r))}
        print(f"B1 {rate_signal} L{L}:", res["levels"][str(L)])
    json.dump(res, open(out, "w"), indent=2)
    del model; torch.cuda.empty_cache()
    return res

BUDGETS = {"bits": calibrate("bits", f"{RUNS}/B_budgets_bits.json"),
           "tokens": calibrate("tokens", f"{RUNS}/B_budgets_tokens.json")}
B1T = pd.DataFrame([{"level": int(L), "rate": rs, **v} for rs, b in BUDGETS.items() for L, v in b["levels"].items()])
B1T.to_csv(f"{RESULTS}/table_B1_budgets.csv", index=False); display(B1T)

# ---- v3: budget-aware decoding window per level, from the SFT model's own bits per token
# max tokens = budget in bits / (bits per T5 token of SFT summaries at that level); min tokens = 0.8 x max
CAPS = {}
for L in CFG["levels"]:
    b, t = BUDGETS["bits"]["levels"][str(L)], BUDGETS["tokens"]["levels"][str(L)]
    bpt = b["sft_median"] / max(t["sft_median"], 1.0)
    mx = max(4, int(math.floor(b["budget"] / bpt)))
    CAPS[L] = (max(2, int(math.floor(GRPO["band_low"] * mx))), mx)

def gen_capped(model, docs, L, num_beams=4, batch_size=16, max_src=None):
    """Beam search inside the level's token window: every summary uses most of its budget, none runs far over."""
    mn, mx = CAPS[L]; model.eval(); outs = []
    for i in range(0, len(docs), batch_size):
        enc = SK_TOK([prompt(d, L) for d in docs[i:i + batch_size]], max_length=max_src or GRPO["max_src"],
                     truncation=True, padding=True, return_tensors="pt").to(DEV)
        with torch.no_grad():
            g = model.generate(**enc, num_beams=num_beams, min_new_tokens=mn, max_new_tokens=mx,
                               no_repeat_ngram_size=3, early_stopping=True)
        outs += [t.strip() for t in SK_TOK.batch_decode(g, skip_special_tokens=True)]
    return outs

# ---- v4: one calibration pass. Summaries cut by the window cost more bits per token than full ones, so v3's window
# overshot the budget by 7-13%. Measure the SFT model inside the window and rescale so its MEDIAN lands at 0.95 B.
_wf = f"{RUNS}/B_window_v4.json"
if os.path.exists(_wf):
    CAPS = {int(k): tuple(v) for k, v in json.load(open(_wf)).items()}; print("B1: found", _wf)
else:
    if DEV == "cpu":
        raise StopSession("window calibration needs a GPU")
    _m = AutoModelForSeq2SeqLM.from_pretrained(SKETCHER).to(DEV).eval()
    _rows = load_corpus(DATASET, "validation", CFG["n_calib"], seed=1)
    for L in CFG["levels"]:
        b = true_bits(gen_capped(_m, [r["doc"] for r in _rows], L))[0]
        B_L = BUDGETS["bits"]["levels"][str(L)]["budget"]; mn, mx = CAPS[L]
        mx2 = max(4, int(math.floor(mx * 0.95 * B_L / np.median(b))))
        CAPS[L] = (max(2, int(math.floor(GRPO["band_low"] * mx2))), mx2)
        print(f"window L{L}: SFT median {np.median(b):.0f} bits in ({mn},{mx}) -> new window {CAPS[L]} for budget {B_L:.0f}")
    json.dump({str(k): v for k, v in CAPS.items()}, open(_wf, "w")); del _m; torch.cuda.empty_cache()
json.dump({str(k): v for k, v in CAPS.items()}, open(f"{RESULTS}/decoding_window.json", "w"))
print("decoding window (min, max new tokens) per level:", CAPS)
