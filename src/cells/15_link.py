# ======== Link to Paper A: what happens to the lossless layer when the sketch is squeezed? ========
# For n_link test documents: L(D) (no sketch), and for SFT / BC-GRPO sketches L(C), L(D|C), Delta, embedded total.
f = f"{RESULTS}/table_link_embedded.csv"
if not os.path.exists(f):
    if DEV == "cpu":
        raise StopSession("link analysis needs a GPU")
    rows = test_rows[: CFG["n_link"]]
    Lfull = []
    for r in tqdm(rows, desc="L(D)"):
        z = CODEC.code_length(r["raw"], ""); Lfull.append(z["bits_sketch"] + z["bits_doc"])   # as in Paper A
    out = []
    for s in ["sft", "sft_cap", "bc_grpo"]:
        for L in CFG["levels"]:
            sub = P[(P.system == s) & (P.level == L)].set_index("i")
            for j, r in enumerate(rows):
                sk = sub.loc[j, "text"]
                c = CODEC.code_length(r["raw"], sk)
                out.append({"system": s, "level": L, "i": j, "chars": len(r["raw"]), "L_C": c["bits_sketch"],
                            "L_D_given_C": c["bits_doc"], "L_D": Lfull[j] + 0.0})
    K = pd.DataFrame(out)
    K["embedded"] = K.L_C + K.L_D_given_C; K["simulcast"] = K.L_C + K.L_D; K["Delta"] = K.embedded - K.L_D
    K.to_csv(f"{RESULTS}/per_doc_link.csv", index=False)
    T = K.groupby(["level", "system"]).apply(lambda g: pd.Series({
        "L_C_bits": g.L_C.mean(), "L_D_given_C_bits": g.L_D_given_C.mean(), "L_D_bits": g.L_D.mean(),
        "Delta_bits": g.Delta.mean(), "Delta_%": 100 * g.Delta.sum() / g.L_D.sum(),
        "recovery_rate": 1 - g.Delta.sum() / g.L_C.sum(),
        "saving_vs_simulcast_%": 100 * (g.simulcast.sum() - g.embedded.sum()) / g.simulcast.sum()})).round(4)
    T.to_csv(f); display(T)
else:
    display(pd.read_csv(f))
