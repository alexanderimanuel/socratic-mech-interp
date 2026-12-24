"""Draw the four figures from results/experiment_results.json. Labels are in Indonesian."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results" / "experiment_results.json"
OUT = BASE / "figures"

BLUE, RED, GREEN, GREY = "#1f4e79", "#b5452c", "#4d7c4a", "#777777"

plt.rcParams.update({
    "font.family": ["Cambria", "DejaVu Serif"], "font.size": 10.5, "axes.titlesize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9.5, "savefig.dpi": 220,
})


def comma(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def probing(d):
    m = d["layer_metrics"]
    x = [r["layer"] for r in m]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for key, c, ls, lab in [
        ("acc_all", "black", "-", "gabungan"), ("acc_id_to_id", GREY, "-", "ID ke ID"),
        ("acc_en_to_id", RED, "--", "EN ke ID"), ("acc_id_to_en", BLUE, ":", "ID ke EN"),
    ]:
        a.plot(x, [r[key] * 100 for r in m], color=c, ls=ls, lw=1.7, label=lab)
    a.set(title="(a) Akurasi probe pada data uji", xlabel="Layer", ylabel="Akurasi (%)", ylim=(45, 103))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, columnspacing=1.1, handlelength=1.7)
    b2 = b.twinx()
    b2.spines["right"].set_visible(True)
    l1 = b.plot(x, [r["cos_id_en"] for r in m], color=BLUE, lw=1.7, label="cosine similarity (kiri)")
    l2 = b2.plot(x, [r["cohens_d_test"] for r in m], color=RED, ls="--", lw=1.7, label="Cohen's d (kanan)")
    b.set(title="(b) Kemiripan arah ID dan EN, serta jarak kedua kelas", xlabel="Layer", ylim=(0, 1))
    b2.set_ylim(0, 4)
    b.legend(l1 + l2, [i.get_label() for i in l1 + l2], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig1_probing_crosslingual.png")


def pca(d):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.8))
    styles = {
        "ID-Socratic": (BLUE, "o", "Indonesia, Sokratik"), "ID-Direct": (RED, "o", "Indonesia, langsung"),
        "EN-Socratic": (BLUE, "^", "Inggris, Sokratik"), "EN-Direct": (RED, "^", "Inggris, langsung"),
    }
    for ax, key, h in zip(axes, ("early", "optimal"), "ab"):
        block = d["pca_geometry"][key]
        for g, (c, mk, lab) in styles.items():
            p = [q for q in block["points"] if q["group"] == g]
            ax.scatter([q["x"] for q in p], [q["y"] for q in p], marker=mk, s=22, label=lab,
                       facecolors=c if mk == "o" else "none", edgecolors=c, linewidths=0.9, alpha=0.85)
        v = block["explained_variance"]
        ax.set(title=f"({h}) Layer {block['layer']}", xlabel=f"PC1 ({comma(v[0]*100)}% varians)",
               ylabel=f"PC2 ({comma(v[1]*100)}% varians)")
    hd, lb = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.5)
    fig.legend(hd, lb, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    save(fig, "fig2_pca_residual_geometry.png")


def logit_lens(d):
    ll, vp = d["logit_lens"], d["vocab_projection"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 2.9))
    a.plot(ll["layers"], ll["socratic_prompt_logit_gap"], color=BLUE, lw=1.7, label="instruksi Sokratik")
    a.plot(ll["layers"], ll["direct_prompt_logit_gap"], color=RED, ls="--", lw=1.7, label="instruksi jawab langsung")
    a.axhline(0, color=GREY, lw=0.7)
    a.set(title="(a) Logit token tanya dikurangi token pernyataan", xlabel="Layer", ylabel="Selisih logit")
    a.legend(loc="lower left")
    names = {
        "؟": "tanda tanya Arab", "？\\n": "tanda tanya CJK + \\n", "🤔": "emoji berpikir",
        "？”": "tanda tanya CJK + kutip", "？": "tanda tanya CJK", "面积约": "Mandarin: 'luasnya sekitar'",
        "又称": "Mandarin: 'disebut juga'", "揩": "aksara Mandarin U+63E9",
    }
    pos = vp["promoted_socratic_tokens"][:6][::-1]
    neg = vp["promoted_direct_tokens"][:6][::-1]
    lab = [names.get(t["token"], t["token"]) for t in neg + pos]
    val = [-t["score"] for t in neg] + [t["score"] for t in pos]
    b.barh(range(len(val)), val, color=[RED] * len(neg) + [BLUE] * len(pos), height=0.62)
    b.axvline(0, color="black", lw=0.7)
    b.set_yticks(range(len(lab)), lab, fontsize=9)
    b.set(title=f"(b) Token teratas dari vektor Sokratik, layer {vp['layer']}", xlabel="Skor proyeksi")
    fig.tight_layout(w_pad=2)
    save(fig, "fig3_logit_lens_vocab.png")


def steering(d):
    s, cl, best = d["caa_steering_sweep"], d["cross_lingual_causal_steering"], d["best_alpha"]
    x = [r["alpha"] for r in s]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for key, c, ls, mk, lab in [
        ("socratic_rate_all", BLUE, "-", "o", "Sokratik"), ("question_rate_all", GREEN, "--", "^", "bertanya"),
        ("direct_spoiler_rate_all", RED, "-.", "s", "membocorkan jawaban"), ("mean_coherence_all", GREY, ":", "D", "koherensi"),
    ]:
        a.plot(x, [r[key] * 100 for r in s], color=c, ls=ls, marker=mk, ms=4, lw=1.6, label=lab)
    a.set(title="(a) 16 pertanyaan, vektor sebahasa", xlabel="α", ylabel="%", ylim=(-3, 103))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, columnspacing=1, handlelength=1.8)
    r0 = next(r for r in s if r["alpha"] == 0)
    r1 = next(r for r in s if r["alpha"] == best)
    q = lambda k: 100 * sum(i["scores"]["is_questioning"] for i in d["qualitative_examples"][k]["id"]) / 8
    groups = [
        ("tanpa steering", GREY, [r0["socratic_rate_id"] * 100, q("baseline_alpha_0"), r0["coherence_id"] * 100]),
        ("vektor ID", BLUE, [r1["socratic_rate_id"] * 100, q("steered_best_alpha"), r1["coherence_id"] * 100]),
        ("vektor EN", RED, [cl["socratic_rate_id"] * 100, cl["question_rate_id"] * 100, cl["mean_coherence_id"] * 100]),
    ]
    for i, (lab, c, v) in enumerate(groups):
        bar = b.bar([k + (i - 1) * 0.27 for k in range(3)], v, 0.25, color=c, label=lab)
        b.bar_label(bar, [comma(n) for n in v], fontsize=8.5, padding=1)
    b.set_xticks(range(3), ["Sokratik", "bertanya", "koherensi"])
    b.set(title=f"(b) 8 pertanyaan berbahasa Indonesia, α = {comma(best)}", ylabel="%", ylim=(0, 108))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig4_caa_causal_steering.png")


def main():
    OUT.mkdir(exist_ok=True)
    d = json.loads(RES.read_text(encoding="utf-8"))
    for f in (probing, pca, logit_lens, steering):
        f(d)


if __name__ == "__main__":
    main()
