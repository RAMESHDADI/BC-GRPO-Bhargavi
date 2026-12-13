# ============ Matched-budget benchmark on the Paper A test documents (same sample, seed 7) ============
def model_mb(m):
    return sum(p.numel() * p.element_size() for p in m.parameters()) / 2 ** 20

def fit_to_budget(text, budget):
    """Longest word prefix of `text` whose coded size fits the bit budget (binary search)."""
    w = text.split(); lo, hi = 1, min(len(w), 400)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if true_bits([" ".join(w[:mid])])[0][0] <= budget: lo = mid
        else: hi = mid - 1
    return " ".join(w[:lo])

BUD = {L: BUDGETS["bits"]["levels"][str(L)]["budget"] for L in CFG["levels"]}

def system_outputs(name, rows, tagset):
    """Outputs of one system at every level, cached on disk so a stopped session resumes per system."""
    f = f"{RESULTS}/outputs_{tagset}_{name.replace('/', '_').replace(':', '_')}.jsonl"
    if os.path.exists(f):
        return [json.loads(l) for l in open(f)]
    if DEV == "cpu":
        raise StopSession(f"B3 needs a GPU for {name}")
    if hours_left() < 0.6:
        raise StopSession(f"B3: not enough time left for {name}")
    docs, recs, size = [r["doc"] for r in rows], [], 0.0
    if name in ["sft", "sft_cap"] + RUNS_TO_TRAIN:
        path = SKETCHER if name in ("sft", "sft_cap") else f"{RUNS}/B_{VER}{name}"
        m = AutoModelForSeq2SeqLM.from_pretrained(path).to(DEV).eval(); size = model_mb(m)
        for L in CFG["levels"]:
            t0 = time.time()
            if name == "sft":                          # Paper A decoding, no window (reused from v1)
                g = [x[0] for x in generate(m, SK_TOK, docs, L, GRPO["max_src"], batch_size=16, num_beams=4)]
            else:                                      # same budget-aware window as the RL models
                g = gen_capped(m, docs, L, num_beams=4)
            ms = 1000 * (time.time() - t0) / len(docs)
            recs += [{"system": name, "level": L, "i": i, "text": x, "ms": ms} for i, x in enumerate(g)]
        del m
    elif name == "lead":
        for L in CFG["levels"]:
            t0 = time.time(); txt = [fit_to_budget(d, BUD[L]) for d in docs]
            ms = 1000 * (time.time() - t0) / len(docs)
            recs += [{"system": name, "level": L, "i": i, "text": t, "ms": ms} for i, t in enumerate(txt)]
    elif name == "sft_fit":                                  # SFT output cut to the budget: the obvious fix
        base = {(r["level"], r["i"]): r["text"] for r in system_outputs("sft", rows, tagset)}
        for L in CFG["levels"]:
            t0 = time.time(); txt = [fit_to_budget(base[(L, i)], BUD[L]) for i in range(len(docs))]
            ms = 1000 * (time.time() - t0) / len(docs)
            recs += [{"system": name, "level": L, "i": i, "text": t, "ms": ms} for i, t in enumerate(txt)]
    elif name.startswith("hf:"):                             # generic summariser, no rate control
        path = name[3:]; tk = AutoTokenizer.from_pretrained(path)
        m = AutoModelForSeq2SeqLM.from_pretrained(path).to(DEV).eval(); size = model_mb(m)
        for L in CFG["levels"]:
            t0, txt = time.time(), []
            for i in range(0, len(docs), 16):
                enc = tk(docs[i:i + 16], max_length=1024, truncation=True, padding=True, return_tensors="pt").to(DEV)
                with torch.no_grad():
                    o = m.generate(**enc, num_beams=4, max_new_tokens=L, min_new_tokens=max(4, L // 3),
                                   no_repeat_ngram_size=3)
                txt += [t.strip() for t in tk.batch_decode(o, skip_special_tokens=True)]
            ms = 1000 * (time.time() - t0) / len(docs)
            recs += [{"system": name.split("/")[-1], "level": L, "i": i, "text": t, "ms": ms} for i, t in enumerate(txt)]
        del m
    torch.cuda.empty_cache()
    for r in recs:
        r["model_MB"] = size
    with open(f, "w") as fh:
        for r in recs: fh.write(json.dumps(r) + "\n")
    print(f"B3 [{tagset}] {name}: {len(recs)} outputs")
    return recs

def score_outputs(O, rows, tagset, bert=True):
    f = f"{RESULTS}/per_output_{tagset}.csv"
    if os.path.exists(f):
        P = pd.read_csv(f)
        if len(P) == len(O):
            return P
    docs, refs = [r["doc"] for r in rows], [r["ref"] for r in rows]
    O = O.copy(); O["text"] = O.text.fillna("")
    T, D, Rf = O.text.tolist(), [docs[i] for i in O.i], [refs[i] for i in O.i]
    for k, v in rouge(T, Rf).items(): O[k] = v
    O["bleu"] = bleu(T, Rf); O["meteor"] = meteor(T, Rf)
    O["bits"], O["coder_tokens"] = true_bits(T)
    O["t5_tokens"] = t5_tokens(T)
    O["budget"] = [BUD[L] for L in O.level]
    O["within_budget"] = (O.bits <= O.budget).astype(float)
    O["overflow_bits"] = np.maximum(0, O.bits - O.budget)
    O["budget_use"] = O.bits / O.budget                                  # share of the budget used
    O["in_band"] = ((O.bits <= O.budget) & (O.bits >= GRPO["band_low"] * O.budget)).astype(float)
    O["bpc_src"] = O.bits / np.array([len(d) for d in D])
    O["sem_src"] = sbert_cosine(T, D, SEM_MODEL, DEV); O["sem_ref"] = sbert_cosine(T, Rf, SEM_MODEL, DEV)
    O["nli"] = nli_scorer().score(D, T)
    O["ppl"] = ppl_scorer()(T)
    if bert:
        O["bertscore"] = bertscore(T, Rf, device=DEV)
    O.to_csv(f, index=False)
    return O

def summarise(P, tagset, anchor="sft_cap", proposed="bc_grpo"):
    cols = [c for c in ["rouge1", "rouge2", "rougeL", "bleu", "meteor", "bertscore", "sem_src", "sem_ref", "nli",
                        "ppl", "bits", "bpc_src", "within_budget", "budget_use", "in_band", "overflow_bits", "t5_tokens", "ms", "model_MB"] if c in P]
    S = P.groupby(["level", "system"])[cols].agg(lambda x: np.nanmedian(x) if x.name == "ppl" else np.nanmean(x)).round(4)
    S.to_csv(f"{RESULTS}/table_main_{tagset}.csv"); sig = []
    for L in CFG["levels"]:
        for ref_sys in (anchor, proposed):
            a = P[(P.level == L) & (P.system == ref_sys)].sort_values("i")
            if not len(a): continue
            for s in P.system.unique():
                if s in (ref_sys, anchor if ref_sys == proposed else None): continue
                b = P[(P.level == L) & (P.system == s)].sort_values("i")
                for mcol in [c for c in ["rougeL", "bertscore", "sem_src", "nli", "bits", "within_budget"] if c in P]:
                    d, lo, hi, p = paired_bootstrap(b[mcol].values, a[mcol].values)
                    sig.append({"level": L, "system": s, "vs": ref_sys, "metric": mcol, "diff": round(d, 4),
                                "ci_low": round(lo, 4), "ci_high": round(hi, 4), "p": round(p, 4)})
    SG = pd.DataFrame(sig); SG.to_csv(f"{RESULTS}/significance_{tagset}.csv", index=False)
    return S, SG

# ---- main benchmark: CNN/DailyMail test documents, all systems
test_rows = load_corpus(DATASET, "test", 2000, seed=7)[: CFG["n_test"]]        # = Paper A test sample
systems = ["sft", "sft_cap"] + RUNS_TO_TRAIN + CFG["baselines"]
O = pd.DataFrame([r for s in systems for r in system_outputs(s, test_rows, "cnndm")])
P = score_outputs(O, test_rows, "cnndm")
S, SG = summarise(P, "cnndm"); display(S)

# ---- unseen domain: XSum, SFT vs BC-GRPO (budgets are the CNN/DM ones; no retraining)
xd_rows = load_corpus(CROSS_DOMAIN, "test", 1000, seed=7)[: CFG["n_xd"]]
OX = pd.DataFrame([r for s in ["sft", "sft_cap", "bc_grpo", "sft_fit"] for r in system_outputs(s, xd_rows, "xsum")])
PX = score_outputs(OX, xd_rows, "xsum", bert=False)
SX, SGX = summarise(PX, "xsum"); display(SX)
