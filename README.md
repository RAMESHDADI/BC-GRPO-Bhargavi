# BC-GRPO: Budget-Constrained Reinforcement Learning for Semantic Text Compression

Code, results and figures for the paper

> Bhargavi, L., & Ramesh, D. *Making every bit count: Budget-constrained reinforcement learning for semantic text compression under a true coded-bit budget.* Manuscript submitted for publication.

**Authors:** Lankela Bhargavi (corresponding, bhargavi.erla1201@gmail.com) and Dr. Dadi Ramesh (dadiramesh44@gmail.com), School of Computer Science and Artificial Intelligence, SR University, Warangal 506371, Telangana, India.

BC-GRPO trains an abstractive sketch generator (flan-t5-base) to respect a budget of **true coded bits**: the exact size of each sketch under the SmolLM2-360M arithmetic coder of [SketchCodec](https://github.com/RAMESHDADI/Text-compression/tree/main/SketchCodec). It combines group-relative policy optimisation (GRPO), a KL anchor to the supervised model, one Lagrange multiplier per length level (16, 32, 64 and 128 tokens) updated by dual ascent, and a budget-aware decoding window that prevents length collapse.

![Policy](figures/Fig2a_policy.png)

![Rate model](figures/Fig2b_rate_model.png)

![Reward and update](figures/Fig2c_reward_update.png)

## Main results (1,000 CNN/DailyMail test articles, budgets 20% below the supervised model)

| Level k | Budget (bits) | Within budget: SFT, windowed → BC-GRPO | Bits per output: SFT, windowed → BC-GRPO | SBERT to source: SFT, windowed → BC-GRPO |
|--:|--:|:--|:--|:--|
| 16 | 105.6 | 59.1% → 64.4% | 101.5 → 99.6 | 0.585 → 0.604 |
| 32 | 164.1 | 57.1% → 74.5% | 159.5 → 144.1 | 0.686 → 0.692 |
| 64 | 206.6 | 59.0% → 76.6% | 201.7 → 182.7 | 0.726 → 0.725 |
| 128 | 381.4 | 67.0% → 73.5% | 361.3 → 350.1 | 0.818 → 0.826 |

- Adherence and bit differences are significant at every level (paired bootstrap, p < 0.001).
- About half of the bit saving comes from cheaper wording (fewer bits per token) and half from slightly shorter outputs.
- On the hardest third of documents, adherence rises by up to 30.6 points.
- With an upper bit bound alone (no decoding window), every level collapses to about 100 bits (Fig. 3).
- The method transfers to XSum without retraining and lowers the overhead of the SketchCodec embedded stream from 0.71–0.75% to 0.45–0.47% at levels 32 and 64.

## Repository layout

| Path | Contents |
|:--|:--|
| `notebook/BC_GRPO_PaperB_Kaggle_v4.ipynb` | The single Kaggle notebook that produced every result in the paper (final version, v4) |
| `notebook/earlier_versions/` | v1 (upper bit bound only, shows the length collapse), v2 (two-sided band) and v3 (token window), kept for transparency |
| `src/cells/` | The notebook's cells as Python files (`01_config.py` … `17_final.py`); `src/build_b.py` assembles them into the notebook, `src/run_test.py` runs an offline smoke test with tiny models |
| `results/table_B1_budgets.csv`, `results/decoding_window.json` | Bit budgets and calibrated decoding windows (Table 4) |
| `results/training_curves.csv` | Per-step training log of the four RL runs (reward terms, bits, adherence, KL, multipliers) |
| `results/cnndm/` | CNN/DailyMail: mean table, paired significance tests, per-output metrics, link to SketchCodec (per document and summary) |
| `results/xsum/` | XSum transfer: mean table and significance tests |
| `results/analysis/` | Mechanism analyses of the paper: full metrics, bit-saving decomposition, difficulty thirds, overshoot sizes |
| `analysis/paper_tables.py` | Recomputes `results/analysis/` from `results/cnndm/per_output_cnndm.csv` |
| `figures/` | Figures 1–5 of the paper; Figure 2 is split into parts (a) policy, (b) rate model and (c) reward and update |
| `paper/` | Manuscript and highlights |

The per-output files contain metrics and bit counts only. Generated sketches and article text are not redistributed, in keeping with the CNN/DailyMail and XSum licences.

## Reproducing the results

1. **Paper A models.** Run the SketchCodec notebook (see the SketchCodec repository) or attach its output. The BC-GRPO notebook looks for the sketcher (`A_sketcher`) and the full coder (`A_coder_full`) anywhere in the Kaggle inputs and identifies them by content.
2. **Run BC-GRPO.** Upload `notebook/BC_GRPO_PaperB_Kaggle_v4.ipynb` to Kaggle, select a T4 GPU and internet access, attach the Paper A output, and choose *Save & Run All*. Each session stops cleanly before Kaggle's 12-hour limit; attach the session's output to the next session and run again, and it resumes from its checkpoints. If outputs of the v1 run are attached, the unchanged systems (SFT, lead, SFT cut to budget, BART-large-CNN) are reused instead of being generated again.
3. **Outputs.** The last cell writes `bcgrpo_results_full_v4.zip`, which holds the files in `results/`.
4. **Analyses.** `python analysis/paper_tables.py` recomputes Tables 7, 9, 10 and 11 of the paper (needs pandas and numpy).

Training settings: 400 steps, 4 documents × 8 sketches per step, AdamW with learning rate 1 × 10⁻⁵, KL weight 0.02, initial multiplier 2.0, dual step 0.2, seed 42; about 1.35 hours per run on one T4.

## Citation

Bhargavi, L., & Ramesh, D. (2026). *Making every bit count: Budget-constrained reinforcement learning for semantic text compression under a true coded-bit budget* [Manuscript submitted for publication]. School of Computer Science and Artificial Intelligence, SR University.

Related: Bhargavi, L., & Ramesh, D. (2026). *SketchCodec: Near-zero-overhead scalable text compression that embeds an abstractive sketch in an exact lossless bitstream* [Manuscript under review].
