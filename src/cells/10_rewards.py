# ---------------------------------------------------------------- shared models for rewards and metrics
_cc = json.load(open(f"{CODER}/coder_config.json"))
CODEC = SketchCoder(CODER, device=DEV, block=_cc.get("block", 512), memory=_cc.get("memory", 256),
                    max_sketch=_cc.get("max_sketch", 160))
SK_TOK = AutoTokenizer.from_pretrained(SKETCHER)

def true_bits(texts, batch_size=32):
    """Bits of the lossy stream S1 = [SK] sketch [DOC] under the Paper A coder, WITHOUT the 160-token cap
    (a capped count would let the policy hide bits in an over-long sketch). Returns (bits, n_coder_tokens)."""
    segs, lens = [], []
    for t in texts:
        ids = encode_text(CODEC.tok, t) if t else []
        segs.append(([CODEC.sk], ids + [CODEC.doc])); lens.append(len(ids))
    return np.array(CODEC._segment_bits(segs, batch_size)), np.array(lens)

def t5_tokens(texts):
    return np.array([len(SK_TOK(t, add_special_tokens=False).input_ids) for t in texts], dtype=float)

def bow_cosine(a, b):
    from collections import Counter
    out = []
    for x, y in zip(a, b):
        cx, cy = Counter(x.lower().split()), Counter(y.lower().split())
        num = sum(cx[w] * cy[w] for w in cx)
        den = (sum(v * v for v in cx.values()) ** .5) * (sum(v * v for v in cy.values()) ** .5) + 1e-9
        out.append(num / den)
    return np.array(out)

_NLI = _PPL = None
def nli_scorer():
    global _NLI
    if _NLI is None: _NLI = NLIScorer(NLI_MODEL, device=DEV)
    return _NLI
def ppl_scorer():
    global _PPL
    if _PPL is None: _PPL = Perplexity(FLU_MODEL, device=DEV)
    return _PPL

def reward_components(docs, outs, refs, h):
    """h: hyper-parameters of the run (GRPO defaults + run changes). Every fidelity term is in [0, 1]."""
    c = {"sem": np.clip(sbert_cosine(outs, docs, SEM_MODEL, DEV), 0, 1)}
    c["nli"] = nli_scorer().score(docs, outs) if h["w_nli"] > 0 else np.zeros(len(outs))
    p = ppl_scorer()(outs)
    c["flu"] = np.clip(1 - np.log(np.maximum(p, 1.0)) / math.log(h["ppl_max"]), 0, 1)
    c["rouge"] = rouge(outs, refs)["rougeL"] if h["w_rouge"] > 0 else np.zeros(len(outs))
    c["bits"], ntok = true_bits(outs)
    c["tokens"] = t5_tokens(outs)
    pen = np.zeros(len(outs))
    pen[[len(o.split()) < 3 for o in outs]] -= 1.0                       # empty / trivial output
    pen[[distinct_n(o, 3) < 0.6 for o in outs]] -= 0.5                   # repetition
    c["degen"] = pen
    c["fid"] = (h["w_sem"] * c["sem"] + h["w_nli"] * c["nli"] + h["w_flu"] * c["flu"]
                + h["w_rouge"] * c["rouge"] + c["degen"])
    c["rate"] = c["bits"] if h.get("rate_signal", "bits") == "bits" else c["tokens"]
    return c
print("reward models ready; coder tokens limit", CODEC.max_sketch)
