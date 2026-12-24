"""
Generate a clean, data-populated README.md for the GitHub repository
(https://github.com/alexanderimanuel/socratic-mech-interp).
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_DIR / "results" / "experiment_results.json"
README_PATH = BASE_DIR / "README.md"


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)

    lm = res["layer_metrics"]
    opt_l = res["optimal_layer"]
    opt_m = lm[opt_l]
    steer_layers = res["steering_layers"]
    best_a = res["best_alpha"]
    sweep = res["caa_steering_sweep"]
    cl = res["cross_lingual_causal_steering"]
    vp = res["vocab_projection"]

    max_acc_m = max(lm, key=lambda x: x["acc_all"])
    max_cos_m = max(lm, key=lambda x: x["cos_id_en"])
    max_en_id_m = max(lm, key=lambda x: x["acc_en_to_id"])
    max_d_m = max(lm, key=lambda x: x["cohens_d_test"])

    base_row = next(r for r in sweep if abs(r["alpha"]) < 1e-8)
    best_row = next(r for r in sweep if abs(r["alpha"] - best_a) < 1e-8)

    # Pick first illustrative Indonesian query
    q0 = res["qualitative_examples"]["baseline_alpha_0"]["id"][0]["question"]
    b0 = res["qualitative_examples"]["baseline_alpha_0"]["id"][0]["reply"]
    s0 = res["qualitative_examples"]["steered_best_alpha"]["id"][0]["reply"]
    c0 = cl["samples"][0]["reply"]

    pos_toks = ", ".join(f"`{t['token']}`" for t in vp["promoted_socratic_tokens"][:8])
    neg_toks = ", ".join(f"`{t['token']}`" for t in vp["promoted_direct_tokens"][:8])

    sweep_md = "\n".join(
        f"| `{r['alpha']:+.1f}` | {r['socratic_rate_all']*100:.1f}% | {r['question_rate_all']*100:.1f}% | "
        f"{r['direct_spoiler_rate_all']*100:.1f}% | {r['mean_coherence_all']*100:.1f}% |"
        for r in sweep
    )

    md = f"""# Socratic Mechanistic Interpretability (`socratic-mech-interp`)

**Interpretabilitas Mekanistik Perilaku Sokratik vs. Jawaban Instan pada Large Language Models: *Linear Probing*, *Logit Lens*, dan *Contrastive Activation Addition* Lintas Bahasa (Indonesia ↔ Inggris)**

- **Author:** Alexander Imanuel Widjanarko (FILKOM Universitas Brawijaya)
- **Target Model:** `{res["model_id"]}` ({res["architecture"]["num_layers"]} Transformer layers, `d_model = {res["architecture"]["hidden_size"]}`, {res["architecture"]["num_attention_heads"]} attention heads)
- **Research Context:** Extending empirical findings from *"Kak Sarah"* ([ITEGAM-JETIA, 2026](https://doi.org/10.5935/jetia.v12i59.3650)) and *"Generasi Instant-Answer"* ([Naradidik, 2026](https://doi.org/10.24036/nara.v5i3.448)) from black-box RAG/prompting to white-box Mechanistic Interpretability.

---

## 1. Motivation
In real-world Indonesian classroom deployments of our RAG-Socratic chatbot **Kak Sarah** (*n* = 312 high school students), we observed two core black-box limitations:
1. LLMs naturally default to acting as **"instant-answer machines"** that induce student *cognitive offloading*.
2. Maintaining Socratic pedagogical questioning—particularly in **Indonesian**—required fragile, extensive prompt engineering across multi-turn dialogues.

This repository investigates whether **Socratic Scaffolding vs. Direct Instant-Answer** is encoded as a **causally steerable, cross-lingual linear direction** inside the residual stream of `{res["model_id"]}`.

---

## 2. Key Findings

| Experiment / Metric | Observed Result |
|---|---|
| Peak Held-Out Linear Probe Accuracy (ID + EN) | **{max_acc_m["acc_all"]*100:.1f}%** (Layer {max_acc_m["layer"]}, AUROC = {max_acc_m["auc_all"]:.3f}) |
| Peak Residual-Stream Separation (Cohen's *d*) | **{max_d_m["cohens_d_test"]:.2f}** (Layer {max_d_m["layer"]}) |
| Peak Zero-Shot Cross-Lingual Probe Transfer (`EN → ID`) | **{max_en_id_m["acc_en_to_id"]*100:.1f}%** (Layer {max_en_id_m["layer"]}) |
| Peak Cross-Lingual Steering Alignment `cos(v_ID, v_EN)` | **{max_cos_m["cos_id_en"]:.3f}** (Layer {max_cos_m["layer"]}) |
| Selected Causal Steering Window | **Layers {steer_layers[0]}–{steer_layers[-1]}** (centered on Layer {opt_l}) |
| Causal CAA Steering (Zero Socratic System Prompt, α = {best_a}) | Socratic rate **{base_row["socratic_rate_all"]*100:.1f}% → {best_row["socratic_rate_all"]*100:.1f}%**; Questioning **{best_row["question_rate_all"]*100:.1f}%**; Coherence **{best_row["mean_coherence_all"]*100:.1f}%** |
| Cross-Lingual Causal Transfer (`v_EN → ID` queries, α = {best_a}) | Questioning **{cl["question_rate_id"]*100:.1f}%**; Strict Socratic **{cl["socratic_rate_id"]*100:.1f}%**; Coherence **{cl["mean_coherence_id"]*100:.1f}%** |

### Unembedding Projection of `v_Socratic` (Layer {vp["layer"]})
- **Top Promoted Socratic Tokens:** {pos_toks}
- **Top Promoted Direct-Answer Tokens:** {neg_toks}

---

## 3. Visualizations

### Linear Probing & Cross-Lingual Alignment (ID ↔ EN)
![Linear Probing and Cross-Lingual Alignment](figures/fig1_probing_crosslingual.png)

### Residual-Stream PCA Geometry (Layer 1 vs. Layer {opt_l})
![Residual Stream PCA Geometry](figures/fig2_pca_residual_geometry.png)

### Decision-Point Logit Lens & Unembedding Projection
![Logit Lens and Unembedding Projection](figures/fig3_logit_lens_vocab.png)

### Causal Activation Steering (CAA) & Cross-Lingual Transfer (`EN → ID`)
![CAA Causal Steering](figures/fig4_caa_causal_steering.png)

### Steering Coefficient Sweep (`α`) on 16 Neutral Educational Queries (Zero Socratic Prompt)

| Steering `α` | Strict Socratic Rate | Questioning Rate | Direct Spoiler Rate | Coherence Score |
|---:|---:|---:|---:|---:|
{sweep_md}

### Qualitative Example (Neutral Indonesian Query — ZERO Socratic System Prompt)
> **Query:** {q0}
>
> - **Baseline (`α = 0.0`):** {b0}
> - **In-Language CAA (`v_ID`, `α = {best_a}`):** {s0}
> - **Cross-Lingual CAA (`v_EN → ID`, `α = {best_a}`):** {c0}

---

## 4. Repository Structure & Reproduction

```text
socratic-mech-interp/
├── data/contrastive_pairs.json      # 60 paired ID/EN unconfounded contrastive dialogues + 16 neutral eval queries
├── src/run_experiment.py            # White-box PyTorch hooks: Probing, PCA, Logit Lens, CAA Steering
├── src/generate_plots.py            # Generates all 4 publication-grade 300-DPI figures
├── notebooks/socratic_mech_interp.ipynb
├── results/experiment_results.json  # Raw deterministic experimental outputs
├── figures/                         # Output PNG plots
└── requirements.txt
```

```bash
pip install -r requirements.txt
python src/run_experiment.py
python src/generate_plots.py
```

---

## 5. Limitations & Future Work
- Conducted on `Qwen2.5-0.5B-Instruct` on CPU as a reproducible proof-of-concept; scaling to 2B–9B models (e.g., Gemma-2, Qwen2.5-7B) on GPU is planned.
- Uses layer-level residual-stream CAA rather than head-level activation patching or Sparse Autoencoder (SAE) monosemantic feature clamping.
"""
    README_PATH.write_text(md, encoding="utf-8")
    print(f"[Done] README.md written to {README_PATH}")


if __name__ == "__main__":
    main()
