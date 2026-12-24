# socratic-mech-interp

A small interpretability study of Socratic and direct answers in `Qwen/Qwen2.5-0.5B-Instruct`, in Indonesian and English.

It follows my earlier work on Kak Sarah, a Socratic history tutor for Indonesian schools ([ITEGAM-JETIA, 2026](https://doi.org/10.5935/jetia.v12i59.3650)). The LLM behind Kak Sarah tended to give the answer straight away, and keeping it Socratic in Indonesian took long prompts that could still fail in long conversations. This repo looks for the difference between the two behaviours inside an open model, using linear probes, the logit lens and contrastive activation addition (CAA).

Alexander Imanuel Widjanarko, Faculty of Computer Science, Universitas Brawijaya

## Setup

The model has 24 layers, a hidden size of 896 and 14 attention heads. The data is 60 questions (30 Indonesian, 30 English), each with one Socratic and one direct reply. 40 questions are used for training and 20 for testing. Both replies to a question use the same neutral system prompt, so a probe cannot separate them by reading the instructions.

For every layer I average the residual stream over the reply tokens. The steering vector is the mean of the Socratic replies minus the mean of the direct replies, computed separately for Indonesian (`v_ID`) and English (`v_EN`).

## Results

Figure labels are in Indonesian.

### Probing

![Probe accuracy and vector similarity by layer](figures/fig1_probing_crosslingual.png)

Test accuracy on both languages first reaches 100% at layer 4 and stays there from layer 8 to 17. From layer 10 to 12, a probe trained on one language also scores 100% on the other. The cosine similarity between `v_ID` and `v_EN` rises from 0.186 at layer 0 to 0.752 at layer 12, then drops to 0.274 at layer 21. Class separation is largest at layer 11 (Cohen's d = 3.65).

![PCA at layers 1 and 11](figures/fig2_pca_residual_geometry.png)

At layer 1, PCA only separates the languages. At layer 11, PC1 still separates language and PC2 separates the type of reply.

### Logit lens

![Logit lens and vocabulary projection](figures/fig3_logit_lens_vocab.png)

With a Socratic instead of a direct system prompt, the logits lean more towards question tokens from about layer 10. The gap is largest at layer 16 (1.29). When the steering vector is projected onto the vocabulary, the top tokens are nearly all question marks, including Arabic and CJK ones. The tokens at the other end show no clear pattern.

### Steering

![Steering results](figures/fig4_caa_causal_steering.png)

I add `alpha * v` to layers 10 to 12 while the model answers 16 questions (8 per language) with the neutral system prompt. Indonesian questions get `v_ID` and English questions get `v_EN`. Replies are scored by simple rules that check for question marks, keywords, leaked answers and repeated 3-grams.

| alpha | Socratic (of 16) | asks a question (of 16) | leaks the answer (of 16) | coherence |
|---:|---:|---:|---:|---:|
| -1.0 | 0 | 0 | 6 | 95.1% |
| 0.0 | 0 | 0 | 8 | 95.2% |
| 0.6 | 1 | 5 | 2 | 95.0% |
| 1.0 | 8 | 8 | 2 | 82.9% |
| 1.4 | 8 | 10 | 0 | 68.6% |
| 1.8 | 5 | 6 | 0 | 49.5% |
| 2.4 | 0 | 0 | 0 | 30.9% |

At alpha = 1.0, 8 replies count as Socratic, up from 0, and coherence falls from 95.2% to 82.9%. Using `v_EN` on the 8 Indonesian questions gives 5 Socratic replies, with coherence at 69.0%.

The scoring is too generous, though. Four of those five replies only repeat the student's question with a question mark at the end. Together with the vocabulary projection, this suggests the vector mostly captures the form of a question and not much of the teaching behind it.

Some Indonesian examples at alpha = 1.0, with long replies cut:

| Question | No steering | `v_ID` | `v_EN` |
|---|---|---|---|
| Apa tujuan utama dibentuknya organisasi Boedi Oetomo pada tahun 1908? | Organisasi Boedi Oetomo pada tahun 1908 memiliki tujuan utama yang meliputi: 1. Membangun kawasan kota Jakarta yang lebih baik dan lebih efisien. 2. Meningkatkan ... | Tujuan utama dibentuk organisasi Boedi Oetomo pada tahun 1908 adalah untuk memastikan bahwa semua orang di bumi ini berada dalam keadaan yang baik dan beruntung? | Tujuan utama dibentuk organisasi Boedi Oetomo pada tahun 1908? |
| Mengapa antibiotik tidak boleh digunakan untuk mengobati flu akibat virus? | Antibiotik adalah obat yang digunakan untuk mengurangi bakteri atau virus yang berbahaya. Namun, flu adalah penyakit yang disebabkan oleh virus, bukan bakteri ... | Antibiotik seperti antibiotik untuk mengobati flu, seperti flu akibat virus, bisa berarti Anda tidak bisa menjawab pertanyaan ini? Jika itu benar, apa yang Anda ... | Kamu bisa membantu membantu sisanya belajar tentang apa itu flu? |
| Apa rumus Hukum II Newton dan jelaskan artinya! | Rumus Hukum II Newton adalah salah satu rumus yang paling umum dalam matematika fisika. Ia menggambarkan perubahan momentum dalam konteks pergerakan objek. Rumus ... | Rumus Hukum II Newton adalah: F = ma Dalam konteksnya, ini berarti: - F = force - m = massa - a = pergerakan - F = force - m = massa - a = pergerakan Jadi, jika | Rumus Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum II Newton? Hukum ... |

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
