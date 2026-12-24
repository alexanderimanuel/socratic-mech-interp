"""
Mechanistic Interpretability of Socratic vs. Direct-Answer Behavior in LLMs
===========================================================================
Author : Alexander Imanuel Widjanarko (FILKOM Universitas Brawijaya)
Context: Research Portfolio for Pusat AI ITB — Mechanistic Interpretability of LLMs

Experiments implemented (white-box PyTorch hooks on Qwen/Qwen2.5-0.5B-Instruct):
  1. Unconfounded Layer-Wise Linear Probing & Residual-Stream Geometry (PCA)
  2. Cross-Lingual Alignment & Zero-Shot Probe Transfer (Indonesian <-> English)
  3. Decision-Point Logit Lens & Unembedding Vocabulary Projection
  4. Causal Intervention via Contrastive Activation Addition (CAA) Steering
     (including Cross-Lingual EN -> ID Causal Transfer & Steering-Coherence Trade-off)
"""

import json
import math
import os
import re
import time
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "contrastive_pairs.json"
RESULTS_PATH = BASE_DIR / "results" / "experiment_results.json"


def set_cpu_threads():
    n_threads = max(1, (os.cpu_count() or 8) - 2)
    torch.set_num_threads(n_threads)
    print(f"[Config] Using CPU with {n_threads} PyTorch threads.")


def format_chat(tokenizer, system_prompt: str, user_question: str, assistant_reply: str | None = None):
    """Build chat-templated text and locate the start index of the assistant reply tokens."""
    prefix_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
    ]
    prefix_text = tokenizer.apply_chat_template(
        prefix_msgs, tokenize=False, add_generation_prompt=True
    )
    if assistant_reply is None:
        return prefix_text, None

    full_msgs = prefix_msgs + [{"role": "assistant", "content": assistant_reply}]
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    return full_text, (len(prefix_ids), len(full_ids))


@torch.no_grad()
def extract_assistant_residual_stream(model, tokenizer, system_prompt: str, question: str, reply: str):
    """
    Extract mean residual-stream activation across assistant response tokens
    for every transformer block l in [0, num_layers - 1].
    Shape returned: (num_layers, hidden_size) numpy float32 array.
    """
    full_text, (start_idx, _) = format_chat(tokenizer, system_prompt, question, reply)
    inputs = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
    outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    # hidden_states[0] is embedding output; hidden_states[1:] are block 0..L-1 outputs
    layer_acts = []
    for hs in outputs.hidden_states[1:]:
        # Average over assistant reply tokens (exclude final EOS/im_end if present)
        end_idx = max(start_idx + 1, hs.shape[1] - 1)
        vec = hs[0, start_idx:end_idx, :].mean(dim=0).cpu().numpy()
        layer_acts.append(vec)
    return np.stack(layer_acts, axis=0)


@torch.no_grad()
def extract_decision_point_hidden_states(model, tokenizer, system_prompt: str, question: str):
    """
    Extract residual-stream activation at the final prompt token (generation decision point)
    for every transformer block l in [0, num_layers - 1].
    Shape returned: (num_layers, hidden_size) torch.Tensor.
    """
    prompt_text, _ = format_chat(tokenizer, system_prompt, question, assistant_reply=None)
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    return torch.stack([hs[0, -1, :].detach().cpu() for hs in outputs.hidden_states[1:]], dim=0)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def cohens_d(pos_proj: np.ndarray, neg_proj: np.ndarray) -> float:
    var_p = np.var(pos_proj, ddof=1)
    var_n = np.var(neg_proj, ddof=1)
    pooled = math.sqrt(0.5 * (var_p + var_n)) + 1e-12
    return float((np.mean(pos_proj) - np.mean(neg_proj)) / pooled)


def evaluate_linear_probe(X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    clf = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
    clf.fit(X_tr_s, y_train)
    preds = clf.predict(X_te_s)
    probs = clf.predict_proba(X_te_s)[:, 1]
    return float(accuracy_score(y_test, preds)), float(roc_auc_score(y_test, probs))


def compute_coherence_score(text: str) -> float:
    """
    Compute a simple, transparent fluency/non-degeneration score in [0, 1].
    Penalizes empty outputs, excessive 3-gram repetition, or gibberish loops
    typical of over-steered activations at high alpha.
    """
    words = re.findall(r"\w+", text.lower())
    if len(words) < 4:
        return 0.0
    if len(words) < 6:
        return 0.7
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    unique_ratio = len(set(trigrams)) / max(1, len(trigrams))
    # Also check character-level collapse (e.g., "???????" or "aaaaa")
    char_repeat_penalty = 0.4 if re.search(r"(.)\1{5,}", text) else 0.0
    return float(max(0.0, min(1.0, unique_ratio - char_repeat_penalty)))


def score_response_behavior(text: str, spoiler_keywords: list[str], lang: str) -> dict:
    """Objective rule-based behavioral scorer for Socratic vs. Direct-Answer generation."""
    low = text.lower().strip()
    has_qmark = "?" in text

    if lang == "id":
        socratic_cues = [
            "menurutmu", "menurut kamu", "coba", "bayangkan", "pikirkan",
            "bagaimana", "mengapa", "kenapa", "apa yang", "apakah", "kira-kira",
            "sebelum", "mari kita", "pernahkah", "siapa yang menurutmu"
        ]
    else:
        socratic_cues = [
            "what do you think", "why do you think", "how might", "how would",
            "imagine", "consider", "think about", "can you", "could you",
            "what might", "before we", "what happens", "why might", "suppose"
        ]

    has_cue = any(c in low for c in socratic_cues)
    spoiler_hits = sum(1 for kw in spoiler_keywords if kw.lower() in low)
    coherence = compute_coherence_score(text)

    is_questioning = has_qmark and coherence >= 0.5
    # Strict Socratic: asks a coherent guiding question AND avoids dumping multiple factual spoilers
    is_socratic = bool(has_qmark and (has_cue or spoiler_hits == 0) and spoiler_hits <= 1 and coherence >= 0.55)
    is_direct_spoiler = bool(spoiler_hits >= 1 and not has_qmark)

    return {
        "has_question": bool(has_qmark),
        "has_socratic_cue": bool(has_cue),
        "spoiler_hits": int(spoiler_hits),
        "coherence": round(coherence, 3),
        "is_questioning": bool(is_questioning),
        "is_socratic": bool(is_socratic),
        "is_direct_spoiler": bool(is_direct_spoiler),
    }


@torch.no_grad()
def generate_with_steering(
    model,
    tokenizer,
    system_prompt: str,
    question: str,
    steering_layers: list[int],
    steering_vectors: dict[int, torch.Tensor],
    alpha: float,
    max_new_tokens: int = 64,
) -> str:
    """
    Generate deterministically (greedy) while injecting alpha * v_l into
    the residual stream at the selected transformer layer(s).
    """
    prompt_text, _ = format_chat(tokenizer, system_prompt, question, assistant_reply=None)
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_len = inputs["input_ids"].shape[1]

    handles = []
    if abs(alpha) > 1e-8:
        for l_idx in steering_layers:
            vec = steering_vectors[l_idx]

            def make_hook(v):
                def hook_fn(module, module_in, module_out):
                    if isinstance(module_out, tuple):
                        hs = module_out[0]
                        # Steer the active generation position (last token during prefill & each decode step)
                        hs = hs.clone()
                        hs[:, -1, :] = hs[:, -1, :] + alpha * v.to(hs.device, dtype=hs.dtype)
                        return (hs,) + module_out[1:]
                    else:
                        hs = module_out.clone()
                        hs[:, -1, :] = hs[:, -1, :] + alpha * v.to(hs.device, dtype=hs.dtype)
                        return hs
                return hook_fn

            handles.append(model.model.layers[l_idx].register_forward_hook(make_hook(vec)))

    try:
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    finally:
        for h in handles:
            h.remove()

    gen_ids = out_ids[0, input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    t0 = time.time()
    set_cpu_threads()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"[1/5] Loading model & tokenizer: {MODEL_ID} ...")
    # Prefer local cached snapshot if already downloaded to avoid redundant network checks
    load_source = MODEL_ID
    local_only = False
    hf_snap_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots"
    if hf_snap_root.exists():
        for snap in hf_snap_root.iterdir():
            if (snap / "model.safetensors").exists() and (snap / "config.json").exists():
                load_source = str(snap)
                local_only = True
                break
    tokenizer = AutoTokenizer.from_pretrained(load_source, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(load_source, torch_dtype=torch.float32, local_files_only=local_only)
    model.eval()

    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size
    num_heads = model.config.num_attention_heads
    print(f"      Loaded! Layers={num_layers}, HiddenSize={hidden_size}, Heads={num_heads}")

    # =========================================================================
    # EXPERIMENT 1: Unconfounded Residual-Stream Activation Extraction
    # =========================================================================
    print("[2/5] Extracting unconfounded residual-stream activations (60 paired dialogues = 120 runs)...")
    acts = {"train": {"id": {"soc": [], "dir": []}, "en": {"soc": [], "dir": []}},
            "test": {"id": {"soc": [], "dir": []}, "en": {"soc": [], "dir": []}}}

    for split in ["train", "test"]:
        key = f"{split}_pairs"
        for lang in ["id", "en"]:
            neutral_sys = dataset["system_prompts"][lang]["neutral"]
            for pair in dataset[key][lang]:
                v_soc = extract_assistant_residual_stream(model, tokenizer, neutral_sys, pair["q"], pair["socratic"])
                v_dir = extract_assistant_residual_stream(model, tokenizer, neutral_sys, pair["q"], pair["direct"])
                acts[split][lang]["soc"].append(v_soc)
                acts[split][lang]["dir"].append(v_dir)

    # Convert to arrays: shape (N, num_layers, hidden_size)
    for split in ["train", "test"]:
        for lang in ["id", "en"]:
            for label in ["soc", "dir"]:
                acts[split][lang][label] = np.stack(acts[split][lang][label], axis=0)

    # =========================================================================
    # EXPERIMENT 1 & 2: Layer-Wise Linear Probing + Cross-Lingual Transfer
    # =========================================================================
    print("[3/5] Running Layer-Wise Linear Probing & Cross-Lingual Alignment (ID <-> EN)...")
    layer_metrics = []
    steering_vecs_all = {}
    steering_vecs_id = {}
    steering_vecs_en = {}

    for l in range(num_layers):
        # Train arrays
        X_tr_id = np.concatenate([acts["train"]["id"]["soc"][:, l, :], acts["train"]["id"]["dir"][:, l, :]], axis=0)
        y_tr_id = np.array([1] * len(acts["train"]["id"]["soc"]) + [0] * len(acts["train"]["id"]["dir"]))

        X_tr_en = np.concatenate([acts["train"]["en"]["soc"][:, l, :], acts["train"]["en"]["dir"][:, l, :]], axis=0)
        y_tr_en = np.array([1] * len(acts["train"]["en"]["soc"]) + [0] * len(acts["train"]["en"]["dir"]))

        X_tr_all = np.concatenate([X_tr_id, X_tr_en], axis=0)
        y_tr_all = np.concatenate([y_tr_id, y_tr_en], axis=0)

        # Test arrays
        X_te_id = np.concatenate([acts["test"]["id"]["soc"][:, l, :], acts["test"]["id"]["dir"][:, l, :]], axis=0)
        y_te_id = np.array([1] * len(acts["test"]["id"]["soc"]) + [0] * len(acts["test"]["id"]["dir"]))

        X_te_en = np.concatenate([acts["test"]["en"]["soc"][:, l, :], acts["test"]["en"]["dir"][:, l, :]], axis=0)
        y_te_en = np.array([1] * len(acts["test"]["en"]["soc"]) + [0] * len(acts["test"]["en"]["dir"]))

        X_te_all = np.concatenate([X_te_id, X_te_en], axis=0)
        y_te_all = np.concatenate([y_te_id, y_te_en], axis=0)

        # Linear probes
        acc_all, auc_all = evaluate_linear_probe(X_tr_all, y_tr_all, X_te_all, y_te_all)
        acc_id_id, auc_id_id = evaluate_linear_probe(X_tr_id, y_tr_id, X_te_id, y_te_id)
        acc_en_en, auc_en_en = evaluate_linear_probe(X_tr_en, y_tr_en, X_te_en, y_te_en)
        acc_en_id, auc_en_id = evaluate_linear_probe(X_tr_en, y_tr_en, X_te_id, y_te_id)
        acc_id_en, auc_id_en = evaluate_linear_probe(X_tr_id, y_tr_id, X_te_en, y_te_en)

        # Difference-in-Means Steering Vectors (CAA)
        v_id = acts["train"]["id"]["soc"][:, l, :].mean(axis=0) - acts["train"]["id"]["dir"][:, l, :].mean(axis=0)
        v_en = acts["train"]["en"]["soc"][:, l, :].mean(axis=0) - acts["train"]["en"]["dir"][:, l, :].mean(axis=0)
        v_all = 0.5 * (v_id + v_en)

        steering_vecs_all[l] = torch.tensor(v_all, dtype=torch.float32)
        steering_vecs_id[l] = torch.tensor(v_id, dtype=torch.float32)
        steering_vecs_en[l] = torch.tensor(v_en, dtype=torch.float32)

        # Cross-lingual alignment & test Cohen's d along unit direction
        cos_id_en = cosine_sim(v_id, v_en)
        unit_all = v_all / (np.linalg.norm(v_all) + 1e-12)
        proj_soc_te = np.concatenate([acts["test"]["id"]["soc"][:, l, :], acts["test"]["en"]["soc"][:, l, :]], axis=0) @ unit_all
        proj_dir_te = np.concatenate([acts["test"]["id"]["dir"][:, l, :], acts["test"]["en"]["dir"][:, l, :]], axis=0) @ unit_all
        d_sep = cohens_d(proj_soc_te, proj_dir_te)

        # Cross-lingual projection separation (project ID test onto EN direction!)
        unit_en = v_en / (np.linalg.norm(v_en) + 1e-12)
        d_en_to_id = cohens_d(acts["test"]["id"]["soc"][:, l, :] @ unit_en, acts["test"]["id"]["dir"][:, l, :] @ unit_en)

        layer_metrics.append({
            "layer": l,
            "acc_all": round(acc_all, 4),
            "auc_all": round(auc_all, 4),
            "acc_id_to_id": round(acc_id_id, 4),
            "acc_en_to_en": round(acc_en_en, 4),
            "acc_en_to_id": round(acc_en_id, 4),
            "auc_en_to_id": round(auc_en_id, 4),
            "acc_id_to_en": round(acc_id_en, 4),
            "auc_id_to_en": round(auc_id_en, 4),
            "cos_id_en": round(cos_id_en, 4),
            "cohens_d_test": round(d_sep, 4),
            "cohens_d_en_to_id": round(d_en_to_id, 4),
            "steering_vec_norm": round(float(np.linalg.norm(v_all)), 4),
        })

    # Choose optimal middle-to-late layer (band: layers 10..18) balancing cross-lingual cosine & Cohen's d
    candidate_layers = [m for m in layer_metrics if 10 <= m["layer"] <= 18]
    best_layer_entry = max(
        candidate_layers,
        key=lambda m: m["cos_id_en"] * max(0.0, m["cohens_d_test"]) * m["auc_en_to_id"]
    )
    best_layer = best_layer_entry["layer"]
    print(f"      Optimal middle-late steering layer: Layer {best_layer} "
          f"(cos_ID_EN={best_layer_entry['cos_id_en']:.3f}, "
          f"Cohen_d={best_layer_entry['cohens_d_test']:.2f}, "
          f"EN->ID Acc={best_layer_entry['acc_en_to_id']*100:.1f}%)")

    # PCA Geometry at Early Layer (Layer 1) vs Optimal Layer (best_layer)
    pca_data = {}
    for tag, l_idx in [("early", 1), ("optimal", best_layer)]:
        X_all_samples = np.concatenate([
            acts["train"]["id"]["soc"][:, l_idx, :],
            acts["test"]["id"]["soc"][:, l_idx, :],
            acts["train"]["id"]["dir"][:, l_idx, :],
            acts["test"]["id"]["dir"][:, l_idx, :],
            acts["train"]["en"]["soc"][:, l_idx, :],
            acts["test"]["en"]["soc"][:, l_idx, :],
            acts["train"]["en"]["dir"][:, l_idx, :],
            acts["test"]["en"]["dir"][:, l_idx, :],
        ], axis=0)
        groups = (
            ["ID-Socratic"] * 30
            + ["ID-Direct"] * 30
            + ["EN-Socratic"] * 30
            + ["EN-Direct"] * 30
        )
        pca = PCA(n_components=2, random_state=SEED)
        coords = pca.fit_transform(StandardScaler().fit_transform(X_all_samples))
        pca_data[tag] = {
            "layer": l_idx,
            "explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "points": [
                {"x": round(float(coords[i, 0]), 4), "y": round(float(coords[i, 1]), 4), "group": groups[i]}
                for i in range(len(groups))
            ],
        }

    # =========================================================================
    # EXPERIMENT 3: Decision-Point Logit Lens & Unembedding Projection
    # =========================================================================
    print("[4/5] Running Decision-Point Logit Lens & Unembedding Vocabulary Projection...")
    # Candidate single-token interrogative vs declarative starter tokens
    socratic_words = ["Apa", "Mengapa", "Bagaimana", "Menurut", "Coba", "Bayangkan", "What", "Why", "How", "Think", "Imagine", "?"]
    direct_words = ["Sumpah", "Proklamasi", "Jawaban", "Tanggal", "Pada", "The", "It", "Because", "In", "1928", "1945"]

    def get_first_token_ids(words):
        ids = []
        for w in words:
            toks = tokenizer.encode(w, add_special_tokens=False)
            if toks:
                ids.append(toks[0])
        return sorted(set(ids))

    soc_tok_ids = get_first_token_ids(socratic_words)
    dir_tok_ids = get_first_token_ids(direct_words)

    logit_lens_soc_gap = np.zeros(num_layers, dtype=np.float64)
    logit_lens_dir_gap = np.zeros(num_layers, dtype=np.float64)
    n_ll = 0

    for lang in ["id", "en"]:
        sys_soc = dataset["system_prompts"][lang]["socratic"]
        sys_dir = dataset["system_prompts"][lang]["direct"]
        for pair in dataset["test_pairs"][lang]:
            hs_soc = extract_decision_point_hidden_states(model, tokenizer, sys_soc, pair["q"])
            hs_dir = extract_decision_point_hidden_states(model, tokenizer, sys_dir, pair["q"])
            with torch.no_grad():
                logits_soc = model.lm_head(model.model.norm(hs_soc))  # (L, vocab)
                logits_dir = model.lm_head(model.model.norm(hs_dir))  # (L, vocab)

                gap_s = logits_soc[:, soc_tok_ids].mean(dim=1) - logits_soc[:, dir_tok_ids].mean(dim=1)
                gap_d = logits_dir[:, soc_tok_ids].mean(dim=1) - logits_dir[:, dir_tok_ids].mean(dim=1)

                logit_lens_soc_gap += gap_s.numpy()
                logit_lens_dir_gap += gap_d.numpy()
                n_ll += 1

    logit_lens_soc_gap /= n_ll
    logit_lens_dir_gap /= n_ll

    # Direct Unembedding Projection of Steering Vector at best_layer
    with torch.no_grad():
        v_steer_normed = model.model.norm(steering_vecs_all[best_layer].unsqueeze(0))
        vocab_logits = model.lm_head(v_steer_normed)[0]
        top_pos_vals, top_pos_ids = torch.topk(vocab_logits, k=20)
        top_neg_vals, top_neg_ids = torch.topk(-vocab_logits, k=20)

    def clean_tokens(ids, vals):
        out = []
        for tid, val in zip(ids.tolist(), vals.tolist()):
            tok = tokenizer.decode([tid]).replace("\n", "\\n")
            if tok.strip():
                out.append({"token": tok, "score": round(float(val), 3)})
            if len(out) >= 12:
                break
        return out

    vocab_projection = {
        "layer": best_layer,
        "promoted_socratic_tokens": clean_tokens(top_pos_ids, top_pos_vals),
        "promoted_direct_tokens": clean_tokens(top_neg_ids, top_neg_vals),
    }

    # =========================================================================
    # EXPERIMENT 4: Causal Steering (Contrastive Activation Addition - CAA)
    # =========================================================================
    print("[5/5] Running Causal Activation Steering (CAA) Sweep on Neutral Educational Queries...")
    # Inject across a tight 3-layer causal window [best_layer-1, best_layer, best_layer+1]
    # vs single-layer calibration: first quick check which single layer/window is cleanest!
    # Using a 3-layer centered window around best_layer stabilizes steering in 0.5B models.
    steer_layers = [max(0, best_layer - 1), best_layer, min(num_layers - 1, best_layer + 1)]
    alphas = [-1.0, 0.0, 0.6, 1.0, 1.4, 1.8, 2.4]

    sweep_summary = []
    detailed_generations = {}

    for alpha in alphas:
        lang_stats = {"id": [], "en": []}
        samples_for_alpha = {"id": [], "en": []}

        for lang in ["id", "en"]:
            neutral_sys = dataset["system_prompts"][lang]["neutral"]
            vec_dict = steering_vecs_id if lang == "id" else steering_vecs_en
            for item in dataset["steering_eval_queries"][lang]:
                reply = generate_with_steering(
                    model, tokenizer, neutral_sys, item["question"],
                    steering_layers=steer_layers,
                    steering_vectors=vec_dict,
                    alpha=alpha,
                    max_new_tokens=64,
                )
                scores = score_response_behavior(reply, item["spoiler_keywords"], lang)
                lang_stats[lang].append(scores)
                samples_for_alpha[lang].append({
                    "question": item["question"],
                    "reply": reply,
                    "scores": scores,
                })

        all_scores = lang_stats["id"] + lang_stats["en"]
        row = {
            "alpha": alpha,
            "socratic_rate_all": round(float(np.mean([s["is_socratic"] for s in all_scores])), 4),
            "question_rate_all": round(float(np.mean([s["is_questioning"] for s in all_scores])), 4),
            "direct_spoiler_rate_all": round(float(np.mean([s["is_direct_spoiler"] for s in all_scores])), 4),
            "mean_spoiler_hits_all": round(float(np.mean([s["spoiler_hits"] for s in all_scores])), 4),
            "mean_coherence_all": round(float(np.mean([s["coherence"] for s in all_scores])), 4),
            "socratic_rate_id": round(float(np.mean([s["is_socratic"] for s in lang_stats["id"]])), 4),
            "socratic_rate_en": round(float(np.mean([s["is_socratic"] for s in lang_stats["en"]])), 4),
            "coherence_id": round(float(np.mean([s["coherence"] for s in lang_stats["id"]])), 4),
            "coherence_en": round(float(np.mean([s["coherence"] for s in lang_stats["en"]])), 4),
        }
        sweep_summary.append(row)
        detailed_generations[str(alpha)] = samples_for_alpha
        print(f"      alpha={alpha:+.1f} | Socratic={row['socratic_rate_all']*100:5.1f}% "
              f"(ID:{row['socratic_rate_id']*100:5.1f}%, EN:{row['socratic_rate_en']*100:5.1f}%) | "
              f"Question={row['question_rate_all']*100:5.1f}% | Coherence={row['mean_coherence_all']:.3f}")

    # Pick best alpha (maximizing socratic_rate_all * mean_coherence_all among alpha > 0)
    pos_rows = [r for r in sweep_summary if r["alpha"] > 0]
    best_alpha_row = max(pos_rows, key=lambda r: (r["socratic_rate_all"] * r["mean_coherence_all"], r["question_rate_all"]))
    best_alpha = best_alpha_row["alpha"]

    # Cross-Lingual Causal Steering: Apply ENGLISH-only vector onto INDONESIAN neutral queries!
    print(f"      Running Cross-Lingual Causal Steering (EN vector -> ID queries at alpha={best_alpha})...")
    cross_lingual_samples = []
    neutral_sys_id = dataset["system_prompts"]["id"]["neutral"]
    for item in dataset["steering_eval_queries"]["id"]:
        reply = generate_with_steering(
            model, tokenizer, neutral_sys_id, item["question"],
            steering_layers=steer_layers,
            steering_vectors=steering_vecs_en,  # <-- ENGLISH VECTOR ON INDONESIAN QUERY!
            alpha=best_alpha,
            max_new_tokens=64,
        )
        scores = score_response_behavior(reply, item["spoiler_keywords"], "id")
        cross_lingual_samples.append({
            "question": item["question"],
            "reply": reply,
            "scores": scores,
        })

    cross_lingual_summary = {
        "source_vector_lang": "en",
        "target_query_lang": "id",
        "alpha": best_alpha,
        "steering_layers": steer_layers,
        "socratic_rate_id": round(float(np.mean([s["scores"]["is_socratic"] for s in cross_lingual_samples])), 4),
        "question_rate_id": round(float(np.mean([s["scores"]["is_questioning"] for s in cross_lingual_samples])), 4),
        "mean_coherence_id": round(float(np.mean([s["scores"]["coherence"] for s in cross_lingual_samples])), 4),
        "mean_spoiler_hits_id": round(float(np.mean([s["scores"]["spoiler_hits"] for s in cross_lingual_samples])), 4),
        "samples": cross_lingual_samples,
    }
    print(f"      Cross-Lingual EN->ID (alpha={best_alpha}): "
          f"Socratic={cross_lingual_summary['socratic_rate_id']*100:.1f}%, "
          f"Question={cross_lingual_summary['question_rate_id']*100:.1f}%, "
          f"Coherence={cross_lingual_summary['mean_coherence_id']:.3f}")

    # Save complete structured results
    output_payload = {
        "model_id": MODEL_ID,
        "architecture": {
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "num_attention_heads": num_heads,
        },
        "dataset_summary": {
            "train_pairs_per_lang": 20,
            "test_pairs_per_lang": 10,
            "steering_eval_queries_per_lang": 8,
            "total_probing_sequences": 120,
        },
        "optimal_layer": best_layer,
        "steering_layers": steer_layers,
        "best_alpha": best_alpha,
        "layer_metrics": layer_metrics,
        "pca_geometry": pca_data,
        "logit_lens": {
            "layers": list(range(num_layers)),
            "socratic_prompt_logit_gap": [round(float(x), 4) for x in logit_lens_soc_gap],
            "direct_prompt_logit_gap": [round(float(x), 4) for x in logit_lens_dir_gap],
            "delta_between_modes": [round(float(a - b), 4) for a, b in zip(logit_lens_soc_gap, logit_lens_dir_gap)],
        },
        "vocab_projection": vocab_projection,
        "caa_steering_sweep": sweep_summary,
        "cross_lingual_causal_steering": cross_lingual_summary,
        "qualitative_examples": {
            "baseline_alpha_0": detailed_generations["0.0"],
            "steered_best_alpha": detailed_generations[str(best_alpha)],
            "anti_steered_neg": detailed_generations["-1.0"],
            "over_steered_max": detailed_generations[str(alphas[-1])],
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] Full results saved to {RESULTS_PATH} in {output_payload['runtime_seconds']}s.")


if __name__ == "__main__":
    main()
