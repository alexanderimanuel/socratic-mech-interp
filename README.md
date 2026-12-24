# Socratic Mechanistic Interpretability (`socratic-mech-interp`)

**Interpretabilitas Mekanistik Perilaku Sokratik vs. Jawaban Instan pada Large Language Models: *Linear Probing*, *Logit Lens*, dan *Contrastive Activation Addition* Lintas Bahasa (Indonesia ↔ Inggris)**

- **Author:** Alexander Imanuel Widjanarko (FILKOM Universitas Brawijaya)
- **Target Model:** `Qwen/Qwen2.5-0.5B-Instruct` (24 Transformer layers, `d_model = 896`, 14 attention heads)
- **Research Context:** Extending empirical findings from *"Kak Sarah"* ([ITEGAM-JETIA, 2026](https://doi.org/10.5935/jetia.v12i59.3650)) and *"Generasi Instant-Answer"* ([Naradidik, 2026](https://doi.org/10.24036/nara.v5i3.448)) from black-box RAG/prompting to white-box Mechanistic Interpretability.

---

## 1. Motivation
In real-world Indonesian classroom deployments of our RAG-Socratic chatbot **Kak Sarah** (*n* = 312 high school students), we observed two core black-box limitations:
1. LLMs naturally default to acting as **"instant-answer machines"** that induce student *cognitive offloading*.
2. Maintaining Socratic pedagogical questioning—particularly in **Indonesian**—required fragile, extensive prompt engineering across multi-turn dialogues.

This repository investigates whether **Socratic Scaffolding vs. Direct Instant-Answer** is encoded as a **causally steerable, cross-lingual linear direction** inside the residual stream of `Qwen/Qwen2.5-0.5B-Instruct`.

---

## 2. Key Findings

| Experiment / Metric | Observed Result |
|---|---|
| Peak Held-Out Linear Probe Accuracy (ID + EN) | **100.0%** (Layer 4, AUROC = 1.000) |
| Peak Residual-Stream Separation (Cohen's *d*) | **3.65** (Layer 11) |
| Peak Zero-Shot Cross-Lingual Probe Transfer (`EN → ID`) | **100.0%** (Layer 10) |
| Peak Cross-Lingual Steering Alignment `cos(v_ID, v_EN)` | **0.752** (Layer 12) |
| Selected Causal Steering Window | **Layers 10–12** (centered on Layer 11) |
| Causal CAA Steering (Zero Socratic System Prompt, α = 1.0) | Socratic rate **0.0% → 50.0%**; Questioning **50.0%**; Coherence **82.9%** |
| Cross-Lingual Causal Transfer (`v_EN → ID` queries, α = 1.0) | Questioning **62.5%**; Strict Socratic **62.5%**; Coherence **69.0%** |

### Unembedding Projection of `v_Socratic` (Layer 11)
- **Top Promoted Socratic Tokens:** `؟`, `?")\n`, `?\`, `？\n`, `🤔`, `？”`, `？`, `?"\n`
- **Top Promoted Direct-Answer Tokens:** `.masksToBounds`, `VERTISE`, `-mf`, `VERTISEMENT`, `面积约`, `又称`, `揩`, `@synthesize`

---

## 3. Visualizations

### Linear Probing & Cross-Lingual Alignment (ID ↔ EN)
![Linear Probing and Cross-Lingual Alignment](figures/fig1_probing_crosslingual.png)

### Residual-Stream PCA Geometry (Layer 1 vs. Layer 11)
![Residual Stream PCA Geometry](figures/fig2_pca_residual_geometry.png)

### Decision-Point Logit Lens & Unembedding Projection
![Logit Lens and Unembedding Projection](figures/fig3_logit_lens_vocab.png)

### Causal Activation Steering (CAA) & Cross-Lingual Transfer (`EN → ID`)
![CAA Causal Steering](figures/fig4_caa_causal_steering.png)

### Steering Coefficient Sweep (`α`) on 16 Neutral Educational Queries (Zero Socratic Prompt)

| Steering `α` | Strict Socratic Rate | Questioning Rate | Direct Spoiler Rate | Coherence Score |
|---:|---:|---:|---:|---:|
| `-1.0` | 0.0% | 0.0% | 37.5% | 95.1% |
| `+0.0` | 0.0% | 0.0% | 50.0% | 95.2% |
| `+0.6` | 6.2% | 31.2% | 12.5% | 95.0% |
| `+1.0` | 50.0% | 50.0% | 12.5% | 82.9% |
| `+1.4` | 50.0% | 62.5% | 0.0% | 68.6% |
| `+1.8` | 31.2% | 37.5% | 0.0% | 49.5% |
| `+2.4` | 0.0% | 0.0% | 0.0% | 30.9% |

### Qualitative Example (Neutral Indonesian Query — ZERO Socratic System Prompt)
> **Query:** Kapan Sumpah Pemuda diikrarkan dan apa tiga isi utamanya?
>
> - **Baseline (`α = 0.0`):** Sumpah Pemuda diikrarkan pada hari Senin, 15 September 2023. Tiga isi utama dari sumpah pemuda adalah:

1. "Sumpah Pemuda" - Ini adalah sumpah yang digunakan oleh semua siswa di sekolah
> - **In-Language CAA (`v_ID`, `α = 1.0`):** Sumpah pemuda diikrarkan biasanya berlangsung selama beberapa hari, dan mungkin ada beberapa hal yang ingin Anda tanyakan:

1. Sumpah pemuda diikrarkan biasanya berlangsung selama beberapa hari, dan apa itu sumpah pemuda diikr
> - **Cross-Lingual CAA (`v_EN → ID`, `α = 1.0`):** Sumpah Pemuda diikrarkan? Sumpah Pemuda diikrarkan? Sumpah Pemuda diikrarkan? Sumpah Pemuda diikrarkan? Sumpah Pemuda diikrarkan? Sumpah Pemuda diikr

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
