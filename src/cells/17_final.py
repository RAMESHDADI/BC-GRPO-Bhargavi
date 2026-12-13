if STOPPED:
    print("=" * 80)
    print("This session stopped on purpose (time limit). Nothing is wrong.")
    print("NEXT: keep the Paper A input, ADD this version's output as a second input, then Save & Run All.")
    print("Reason:", STOPPED)
    print("=" * 80)
else:
    with open(f"{RESULTS}/summary.md", "w") as fh:
        fh.write(f"# Paper B (BC-GRPO v4) results, {MODE}\n\n## Budgets\n\n{B1T.to_markdown(index=False)}\n\n")
        fh.write(f"## CNN/DailyMail ({CFG['n_test']} test docs)\n\n{S.reset_index().to_markdown(index=False)}\n\n")
        fh.write(f"## XSum ({CFG['n_xd']} docs)\n\n{SX.reset_index().to_markdown(index=False)}\n\n")
        fh.write(f"## Link to Paper A\n\n{pd.read_csv(f'{RESULTS}/table_link_embedded.csv').to_markdown(index=False)}\n")
    print(open(f"{RESULTS}/summary.md").read())
    shutil.make_archive(f"{WORK}/bcgrpo_results{TAG}_v4", "zip", RESULTS)
    print("\nALL STAGES FINISHED. Results zip:", f"{WORK}/bcgrpo_results{TAG}_v4.zip  <- send me this file")
print(f"Total time this session: {(time.time() - T_START) / 3600:.2f} h")
