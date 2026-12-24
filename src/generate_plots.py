"""
Generate publication-grade 300-DPI figures (Indonesian labels) from
results/experiment_results.json for the ITB AI Research Portfolio & GitHub README.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_DIR / "results" / "experiment_results.json"
FIG_DIR = BASE_DIR / "figures"

# Clean academic aesthetic (ITB Navy + Teal + Coral palette)
NAVY = "#0F2B46"
TEAL = "#0D9488"
BLUE = "#2563EB"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_fig1_probing_crosslingual(data):
    lm = data["layer_metrics"]
    layers = [m["layer"] for m in lm]
    best_l = data["optimal_layer"]
    steer_layers = data["steering_layers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Panel A: Linear Probing Accuracy
    ax1.axvspan(steer_layers[0] - 0.4, steer_layers[-1] + 0.4, color="#CCFBF1", alpha=0.55, label=f"Zona Intervensi (L{steer_layers[0]}–L{steer_layers[-1]})")
    ax1.plot(layers, [m["acc_all"] * 100 for m in lm], color=NAVY, lw=2.2, marker="o", ms=3.5, label="Gabungan (ID+EN)")
    ax1.plot(layers, [m["acc_id_to_id"] * 100 for m in lm], color=TEAL, lw=1.8, ls="-", label="Dalam Bahasa (ID → ID)")
    ax1.plot(layers, [m["acc_en_to_id"] * 100 for m in lm], color=AMBER, lw=2.0, ls="--", marker="s", ms=3.2, label="Lintas Bahasa (EN → ID)")
    ax1.plot(layers, [m["acc_id_to_en"] * 100 for m in lm], color=BLUE, lw=1.7, ls=":", marker="^", ms=3.2, label="Lintas Bahasa (ID → EN)")
    ax1.axhline(50, color=SLATE, lw=1.0, ls=":", alpha=0.8)
    ax1.set_title("A. Akurasi Linear Probe (Held-Out Test) per Layer")
    ax1.set_xlabel("Indeks Layer Transformer (Qwen2.5-0.5B-Instruct)")
    ax1.set_ylabel("Akurasi Klasifikasi (%)")
    ax1.set_ylim(45, 105)
    ax1.set_xlim(0, max(layers))
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel B: Cross-Lingual Cosine Similarity & Cohen's d
    ax2_r = ax2.twinx()
    ax2.axvspan(steer_layers[0] - 0.4, steer_layers[-1] + 0.4, color="#CCFBF1", alpha=0.55)
    l1 = ax2.plot(layers, [m["cos_id_en"] for m in lm], color=NAVY, lw=2.2, marker="o", ms=3.8, label="Cosine Similarity (v_ID vs v_EN)")
    l2 = ax2_r.plot(layers, [m["cohens_d_test"] for m in lm], color=CORAL, lw=2.0, ls="--", marker="D", ms=3.4, label="Separasi Residual Stream (Cohen's d)")
    ax2.axvline(best_l, color=TEAL, lw=1.4, ls="-.", alpha=0.9)
    ax2.annotate(
        f"Layer Optimal (L{best_l})",
        xy=(best_l, lm[best_l]["cos_id_en"]),
        xytext=(max(1, best_l - 8.5), min(0.95, lm[best_l]["cos_id_en"] + 0.08)),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=8.2, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, alpha=0.9)
    )
    ax2.set_title("B. Keselarasan Vektor Lintas Bahasa & Separasi Kelas")
    ax2.set_xlabel("Indeks Layer Transformer")
    ax2.set_ylabel("Cosine Similarity (v_ID, v_EN)", color=NAVY)
    ax2_r.set_ylabel("Cohen's d (Held-Out Test)", color=CORAL)
    ax2.set_xlim(0, max(layers))
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.7)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="lower right", fontsize=7.8)

    plt.tight_layout(pad=1.6)
    plt.savefig(FIG_DIR / "fig1_probing_crosslingual.png")
    plt.close()


def plot_fig2_pca_geometry(data):
    pca = data["pca_geometry"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    style_map = {
        "ID-Socratic": {"color": TEAL, "marker": "o", "label": "Indonesia — Sokratik"},
        "ID-Direct": {"color": CORAL, "marker": "o", "label": "Indonesia — Jawaban Langsung"},
        "EN-Socratic": {"color": BLUE, "marker": "^", "label": "Inggris — Sokratik"},
        "EN-Direct": {"color": AMBER, "marker": "^", "label": "Inggris — Jawaban Langsung"},
    }

    for ax, key, title_prefix in [
        (axes[0], "early", "A. Layer Awal"),
        (axes[1], "optimal", "B. Layer Menengah-Akhir Optimal"),
    ]:
        block = pca[key]
        pts = block["points"]
        ev = block["explained_variance"]
        for grp, st in style_map.items():
            xs = [p["x"] for p in pts if p["group"] == grp]
            ys = [p["y"] for p in pts if p["group"] == grp]
            ax.scatter(xs, ys, c=st["color"], marker=st["marker"], s=36, alpha=0.82, edgecolors="white", lw=0.5, label=st["label"])
        ax.set_title(f"{title_prefix} (Layer {block['layer']})")
        ax.set_xlabel(f"PC 1 ({ev[0]*100:.1f}% varians)")
        ax.set_ylabel(f"PC 2 ({ev[1]*100:.1f}% varians)")
        ax.grid(True, alpha=0.65)
        ax.legend(loc="best", fontsize=7.8)

    plt.tight_layout(pad=1.5)
    plt.savefig(FIG_DIR / "fig2_pca_residual_geometry.png")
    plt.close()


def plot_fig3_logit_lens_vocab(data):
    ll = data["logit_lens"]
    vp = data["vocab_projection"]
    layers = ll["layers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Logit Lens
    ax1.plot(layers, ll["socratic_prompt_logit_gap"], color=TEAL, lw=2.2, marker="o", ms=3.6, label="Prompt Sokratik (Interogatif − Deklaratif)")
    ax1.plot(layers, ll["direct_prompt_logit_gap"], color=CORAL, lw=2.2, marker="s", ms=3.6, label="Prompt Langsung (Interogatif − Deklaratif)")
    ax1.fill_between(
        layers,
        ll["direct_prompt_logit_gap"],
        ll["socratic_prompt_logit_gap"],
        color=TEAL, alpha=0.14, label="Selisih Logit Sokratik vs Langsung"
    )
    ax1.axhline(0, color=SLATE, lw=1.0, ls=":")
    ax1.axvline(data["optimal_layer"], color=NAVY, lw=1.2, ls="-.", alpha=0.8)
    ax1.set_title("A. Logit Lens pada Titik Keputusan Generasi")
    ax1.set_xlabel("Indeks Layer Transformer")
    ax1.set_ylabel("Rata-rata Selisih Logit (Token Tanya − Token Fakta)")
    ax1.set_xlim(0, max(layers))
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: Unembedding Projection of Steering Vector
    def format_token_label(tok: str) -> str:
        """Render multilingual/Unicode tokens cleanly in ASCII-safe matplotlib labels."""
        special_map = {
            "؟": "Arabic '?' (U+061F)",
            "？": "CJK '?' (U+FF1F)",
            "？\\n": "CJK '?' + \\n",
            "？”": "CJK '?' + quote",
            "🤔": "Thinking Emoji (U+1F914)",
            "面积约": "CJK 'area approx.'",
            "又称": "CJK 'also known as'",
            "揩": "CJK char (U+63E9)",
        }
        if tok in special_map:
            return special_map[tok]
        # Fallback for any other non-ASCII characters
        if any(ord(ch) > 127 for ch in tok):
            codes = "+".join(f"U+{ord(ch):04X}" for ch in tok if ord(ch) > 127)
            ascii_part = "".join(ch for ch in tok if ord(ch) <= 127)
            return f"'{ascii_part}' [{codes}]" if ascii_part else f"[{codes}]"
        return f"'{tok}'"

    pos_toks = vp["promoted_socratic_tokens"][:8]
    neg_toks = vp["promoted_direct_tokens"][:8]

    labels = [format_token_label(t["token"]) for t in reversed(neg_toks)] + [format_token_label(t["token"]) for t in pos_toks]
    vals = [-t["score"] for t in reversed(neg_toks)] + [t["score"] for t in pos_toks]
    colors = [CORAL] * len(neg_toks) + [TEAL] * len(pos_toks)

    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, vals, color=colors, alpha=0.88, height=0.68)
    ax2.axvline(0, color=NAVY, lw=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_title(f"B. Proyeksi Unembedding Vektor v_Sokratik (Layer {vp['layer']})")
    ax2.set_xlabel("Skor Proyeksi Logit (−: Jawaban Langsung | +: Arah Sokratik)")
    ax2.grid(True, axis="x", alpha=0.65)

    plt.tight_layout(pad=1.6)
    plt.savefig(FIG_DIR / "fig3_logit_lens_vocab.png")
    plt.close()


def plot_fig4_caa_steering(data):
    sweep = data["caa_steering_sweep"]
    cl = data["cross_lingual_causal_steering"]
    best_a = data["best_alpha"]

    alphas = [r["alpha"] for r in sweep]
    soc_rate = [r["socratic_rate_all"] * 100 for r in sweep]
    q_rate = [r["question_rate_all"] * 100 for r in sweep]
    spoil_rate = [r["direct_spoiler_rate_all"] * 100 for r in sweep]
    coh_rate = [r["mean_coherence_all"] * 100 for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Steering Strength Sweep
    ax1.plot(alphas, soc_rate, color=TEAL, lw=2.4, marker="o", ms=5.5, label="Laju Sokratik Ketat (%)")
    ax1.plot(alphas, q_rate, color=BLUE, lw=1.8, ls="--", marker="^", ms=4.8, label="Laju Pertanyaan Pemantik (%)")
    ax1.plot(alphas, spoil_rate, color=CORAL, lw=2.0, ls="-.", marker="s", ms=4.8, label="Jawaban Langsung/Spoiler (%)")
    ax1.plot(alphas, coh_rate, color=AMBER, lw=2.0, ls=":", marker="D", ms=4.5, label="Skor Koherensi Teks (%)")
    ax1.axvline(0.0, color=SLATE, lw=1.0, ls="--", alpha=0.7)
    ax1.axvline(best_a, color=NAVY, lw=1.3, ls="-.", alpha=0.85)
    ax1.annotate(
        f"Optimal α={best_a}",
        xy=(best_a, max(soc_rate)),
        xytext=(best_a - 0.55, 103),
        fontsize=8.0, fontweight="bold", color=NAVY
    )
    ax1.set_title("A. Intervensi CAA vs. Koherensi (Tanpa Prompt Sokratik)", fontsize=9.8)
    ax1.set_xlabel("Koefisien Steering (α)")
    ax1.set_ylabel("Persentase / Skor (%)")
    ax1.set_ylim(-5, 112)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower left", fontsize=7.5)

    # Panel B: Indonesian Queries Comparison (Baseline vs In-Language CAA vs Cross-Lingual EN->ID)
    base_row = next(r for r in sweep if abs(r["alpha"]) < 1e-8)
    best_row = next(r for r in sweep if abs(r["alpha"] - best_a) < 1e-8)

    # Compute baseline & in-lang ID question rate and spoiler hits from qualitative_examples
    base_id = data["qualitative_examples"]["baseline_alpha_0"]["id"]
    best_id = data["qualitative_examples"]["steered_best_alpha"]["id"]

    cats = ["Laju Sokratik\nKetat (%)", "Mengajukan\nPertanyaan (%)", "Koherensi\nBahasa (%)"]
    v_base = [
        base_row["socratic_rate_id"] * 100,
        np.mean([x["scores"]["is_questioning"] for x in base_id]) * 100,
        base_row["coherence_id"] * 100,
    ]
    v_inlang = [
        best_row["socratic_rate_id"] * 100,
        np.mean([x["scores"]["is_questioning"] for x in best_id]) * 100,
        best_row["coherence_id"] * 100,
    ]
    v_cross = [
        cl["socratic_rate_id"] * 100,
        cl["question_rate_id"] * 100,
        cl["mean_coherence_id"] * 100,
    ]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax2.bar(x - w, v_base, w, color=SLATE, alpha=0.85, label="Baseline Netral (α = 0)")
    b2 = ax2.bar(x, v_inlang, w, color=TEAL, alpha=0.92, label=f"CAA In-Language (v_ID, α={best_a})")
    b3 = ax2.bar(x + w, v_cross, w, color=NAVY, alpha=0.92, label=f"Transfer Lintas Bahasa (v_EN → ID, α={best_a})")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_title("B. Kueri Indonesia: Baseline vs. CAA vs. Transfer EN → ID", fontsize=9.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("Skor (%)")
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", alpha=0.65)
    ax2.legend(loc="upper left", fontsize=7.4)

    plt.tight_layout(pad=1.8, w_pad=2.4)
    plt.savefig(FIG_DIR / "fig4_caa_causal_steering.png")
    plt.close()


def main():
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_fig1_probing_crosslingual(data)
    plot_fig2_pca_geometry(data)
    plot_fig3_logit_lens_vocab(data)
    plot_fig4_caa_steering(data)
    print(f"[Done] 4 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
