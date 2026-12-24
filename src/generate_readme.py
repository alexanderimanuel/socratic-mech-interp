"""Write README.md, filling in the numbers from results/experiment_results.json."""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_DIR / "results" / "experiment_results.json"
README_PATH = BASE_DIR / "README.md"
EXAMPLES = (2, 7, 6)  # Boedi Oetomo, antibiotics, Newton's second law (a failure case)


def shorten(text, limit=165):
    text = " ".join(text.replace("\\[", "").replace("\\]", "").replace("|", "\\|").split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",.:") + " ..."
    return text


def main():
    res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    lm, sweep = res["layer_metrics"], res["caa_steering_sweep"]
    cl, arch = res["cross_lingual_causal_steering"], res["architecture"]
    base = next(r for r in sweep if r["alpha"] == 0)
    best = next(r for r in sweep if r["alpha"] == res["best_alpha"])
    cos_max = max(lm, key=lambda m: m["cos_id_en"])
    d_max = max(lm, key=lambda m: m["cohens_d_test"])
    first_perfect = next(m["layer"] for m in lm if m["acc_all"] == 1)
    gap = res["logit_lens"]["delta_between_modes"]

    sweep_md = "\n".join(
        f"| {r['alpha']:.1f} | {r['socratic_rate_all'] * 16:.0f} | {r['question_rate_all'] * 16:.0f} | "
        f"{r['direct_spoiler_rate_all'] * 16:.0f} | {r['mean_coherence_all'] * 100:.1f}% |"
        for r in sweep
    )
    plain = res["qualitative_examples"]["baseline_alpha_0"]["id"]
    steered = res["qualitative_examples"]["steered_best_alpha"]["id"]
    examples_md = "\n".join(
        "| " + " | ".join(shorten(t) for t in (
            plain[i]["question"], plain[i]["reply"], steered[i]["reply"], cl["samples"][i]["reply"])) + " |"
        for i in EXAMPLES
    )

    md = f"""# socratic-mech-interp

A small interpretability study of Socratic and direct answers in `{res["model_id"]}`, in Indonesian and English.

It follows my earlier work on Kak Sarah, a Socratic history tutor for Indonesian schools ([ITEGAM-JETIA, 2026](https://doi.org/10.5935/jetia.v12i59.3650)). The LLM behind Kak Sarah tended to give the answer straight away, and keeping it Socratic in Indonesian took long prompts that could still fail in long conversations. This repo looks for the difference between the two behaviours inside an open model, using linear probes, the logit lens and contrastive activation addition (CAA).

Alexander Imanuel Widjanarko, Faculty of Computer Science, Universitas Brawijaya

## Setup

The model has {arch["num_layers"]} layers, a hidden size of {arch["hidden_size"]} and {arch["num_attention_heads"]} attention heads. The data is 60 questions (30 Indonesian, 30 English), each with one Socratic and one direct reply. 40 questions are used for training and 20 for testing. Both replies to a question use the same neutral system prompt, so a probe cannot separate them by reading the instructions.

For every layer I average the residual stream over the reply tokens. The steering vector is the mean of the Socratic replies minus the mean of the direct replies, computed separately for Indonesian (`v_ID`) and English (`v_EN`).

## Results

Figure labels are in Indonesian.

### Probing

![Probe accuracy and vector similarity by layer](figures/fig1_probing_crosslingual.png)

Test accuracy on both languages first reaches 100% at layer {first_perfect} and stays there from layer 8 to 17. From layer 10 to 12, a probe trained on one language also scores 100% on the other. The cosine similarity between `v_ID` and `v_EN` rises from {lm[0]["cos_id_en"]:.3f} at layer 0 to {cos_max["cos_id_en"]:.3f} at layer {cos_max["layer"]}, then drops to {lm[21]["cos_id_en"]:.3f} at layer 21. Class separation is largest at layer {d_max["layer"]} (Cohen's d = {d_max["cohens_d_test"]:.2f}).

![PCA at layers 1 and 11](figures/fig2_pca_residual_geometry.png)

At layer 1, PCA only separates the languages. At layer 11, PC1 still separates language and PC2 separates the type of reply.

### Logit lens

![Logit lens and vocabulary projection](figures/fig3_logit_lens_vocab.png)

With a Socratic instead of a direct system prompt, the logits lean more towards question tokens from about layer 10. The gap is largest at layer {gap.index(max(gap))} ({max(gap):.2f}). When the steering vector is projected onto the vocabulary, the top tokens are nearly all question marks, including Arabic and CJK ones. The tokens at the other end show no clear pattern.

### Steering

![Steering results](figures/fig4_caa_causal_steering.png)

I add `alpha * v` to layers {res["steering_layers"][0]} to {res["steering_layers"][-1]} while the model answers 16 questions (8 per language) with the neutral system prompt. Indonesian questions get `v_ID` and English questions get `v_EN`. Replies are scored by simple rules that check for question marks, keywords, leaked answers and repeated 3-grams.

| alpha | Socratic (of 16) | asks a question (of 16) | leaks the answer (of 16) | coherence |
|---:|---:|---:|---:|---:|
{sweep_md}

At alpha = {best["alpha"]:.1f}, {best["socratic_rate_all"] * 16:.0f} replies count as Socratic, up from {base["socratic_rate_all"] * 16:.0f}, and coherence falls from {base["mean_coherence_all"] * 100:.1f}% to {best["mean_coherence_all"] * 100:.1f}%. Using `v_EN` on the 8 Indonesian questions gives {cl["socratic_rate_id"] * 8:.0f} Socratic replies, with coherence at {cl["mean_coherence_id"] * 100:.1f}%.

The scoring is too generous, though. Four of those five replies only repeat the student's question with a question mark at the end. Together with the vocabulary projection, this suggests the vector mostly captures the form of a question and not much of the teaching behind it.

Some Indonesian examples at alpha = {best["alpha"]:.1f}, with long replies cut:

| Question | No steering | `v_ID` | `v_EN` |
|---|---|---|---|
{examples_md}

## Limitations

- This is one 0.5B model, run on a CPU. Larger models may behave differently.
- The analysis stops at the layer level. I have not looked at individual attention heads, MLPs or SAE features yet.
- The scoring rules cannot tell a guiding question from a repeated one. That needs human raters.

## Running it

```bash
pip install -r requirements.txt
python src/run_experiment.py
python src/generate_plots.py
python src/generate_readme.py
```

The prompts and replies are in `data/contrastive_pairs.json` and the raw output is in `results/experiment_results.json`. `notebooks/socratic_mech_interp.ipynb` loads those results and shows the figures.
"""
    README_PATH.write_text(md, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
