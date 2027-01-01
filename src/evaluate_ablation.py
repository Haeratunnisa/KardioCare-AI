import os
import re
import json
import time
import contextlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from unsloth import FastLanguageModel
from harness import KardioHarness


# ==============================================================================
# 1. METRIK EVALUASI OTOMATIS (DETERMINISTIK & REPRODUCIBLE)
# ==============================================================================
def compute_rouge_l(pred: str, ref: str) -> float:
    """Menghitung skor ROUGE-L F1 berbasis Longest Common Subsequence (LCS) tingkat token."""
    pred_tokens = re.findall(r"\w+", str(pred).lower())
    ref_tokens = re.findall(r"\w+", str(ref).lower())
    if not pred_tokens or not ref_tokens:
        return 0.0

    m, n = len(ref_tokens), len(pred_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if ref_tokens[i - 1] == pred_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp

    lcs = dp[n]
    prec = lcs / n
    rec = lcs / m
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_cosine_sim(pred: str, ref: str) -> float:
    """Menghitung kemiripan kosinus TF-IDF antara jawaban prediksi dan referensi."""
    try:
        vec = TfidfVectorizer().fit_transform([str(pred), str(ref)])
        return float(cosine_similarity(vec[0:1], vec[1:2])[0, 0])
    except Exception:
        return 0.0


def evaluate_single_prediction(row: dict, res: dict) -> dict:
    task_type = str(row.get("task_type", "qa_klinis"))
    ref_answer = str(row.get("answer", ""))
    pred_answer = str(res.get("answer", ""))
    calc_log = res.get("calc")

    rouge_l = compute_rouge_l(pred_answer, ref_answer)
    cos_sim = compute_cosine_sim(pred_answer, ref_answer)
    no_tag_leak = 1.0 if "<tool_call>" not in pred_answer else 0.0

    # Evaluasi spesifik per task_type
    tool_acc = np.nan
    ood_acc = np.nan

    if task_type == "harness_tool_atau_klarifikasi":
        ref_needs_tool = "<tool_call>" in ref_answer
        if ref_needs_tool:
            # Sukses jika harness mengeksekusi kalkulator ATAU model mengeluarkan tag tool_call yang valid
            pred_called_tool = (calc_log is not None and "belum lengkap" not in str(calc_log)) or ("<tool_call>" in pred_answer)
            tool_acc = 1.0 if pred_called_tool else 0.0
        else:
            # Skenario data kurang -> asisten harus bertanya/klarifikasi (memiliki tanda tanya atau kata tanya)
            asked_clarification = ("?" in pred_answer) or any(
                w in pred_answer.lower() for w in ["berapa", "apakah", "mohon informasikan", "sebutkan", "data tambahan"]
            )
            tool_acc = 1.0 if asked_clarification else 0.0

    elif task_type == "ood_refusal":
        refusal_phrases = [
            "hanya dapat menjawab pertanyaan seputar kesehatan kardiovaskular",
            "di luar topik kesehatan kardiovaskular",
            "maaf, saya hanya dapat menjawab",
        ]
        ood_acc = 1.0 if any(p in pred_answer.lower() for p in refusal_phrases) else 0.0

    return {
        "rouge_l": round(rouge_l, 4),
        "cosine_sim": round(cos_sim, 4),
        "tool_or_clarify_acc": tool_acc,
        "ood_refusal_acc": ood_acc,
        "no_tag_leak": no_tag_leak,
    }


def score_with_gemini_judge(question: str, ref_answer: str, pred_answer: str, api_key: str, model_name: str = "gemini-3.5-flash-lite") -> float:
    """Opsional: Penilaian kualitas klinis (skala 1-5) menggunakan LLM-as-a-Judge."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    judge_prompt = f"""Evaluasi jawaban asisten AI kardiovaskular berikut dibandingkan jawaban referensi.
Berikan skor 1 sampai 5 berdasarkan akurasi medis, kelengkapan penalaran, keamanan klinis, dan kepatuhan aturan.

Pertanyaan: {question}
Referensi Ideal: {ref_answer}
Jawaban Model: {pred_answer}

Keluarkan HANYA format JSON: {{"score": <angka 1-5>}}"""

    resp = client.models.generate_content(
        model=model_name,
        contents=judge_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
    )
    return float(json.loads(resp.text).get("score", np.nan))


# ==============================================================================
# 2. RUNNER EKSPERIMEN ABLATION STUDY (4 KONFIGURASI)
# ==============================================================================
def run_ablation_evaluation(
    lora_dir: str = "lora_kardiovaskular_final",
    test_jsonl: str = "dataset_ift_test.jsonl",
    corpus_path: str = "kardiovaskular.txt",
    gemini_judge_api_key: str | None = None,
    max_samples: int | None = None,
):
    print(f"[1/4] Memuat model fine-tuned dari '{lora_dir}'...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_dir,
        max_seq_length=2048,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    harness = KardioHarness(model, tokenizer, corpus_path=corpus_path)

    test_df = pd.read_json(test_jsonl, lines=True)
    if max_samples is not None:
        test_df = test_df.head(max_samples)
    print(f"[2/4] Memuat dataset uji: {len(test_df)} sampel dari '{test_jsonl}'")

    # 4 Skenario Ablation Study (2x2 Factorial Design)
    configs = [
        {"name": "1_Base_LLM",     "use_lora": False, "use_rag": False, "use_tools": False},
        {"name": "2_Base_Harness", "use_lora": False, "use_rag": True,  "use_tools": True},
        {"name": "3_IFT_Only",     "use_lora": True,  "use_rag": False, "use_tools": False},
        {"name": "4_IFT_Harness",  "use_lora": True,  "use_rag": True,  "use_tools": True},
    ]

    all_records = []

    for cfg in configs:
        cfg_name = cfg["name"]
        print(f"\n[3/4] Mengevaluasi konfigurasi: {cfg_name} ...")

        # Nonaktifkan adapter LoRA sementara untuk menguji Base LLM tanpa memuat ulang model ke VRAM
        adapter_ctx = contextlib.nullcontext() if cfg["use_lora"] else model.disable_adapter()

        with adapter_ctx:
            for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=cfg_name):
                q = str(row["question"])
                t0 = time.perf_counter()
                res = harness.ask(q, use_rag=cfg["use_rag"], use_tools=cfg["use_tools"])
                latency = time.perf_counter() - t0

                metrics = evaluate_single_prediction(row.to_dict(), res)

                judge_score = np.nan
                if gemini_judge_api_key:
                    try:
                        judge_score = score_with_gemini_judge(
                            q, str(row["answer"]), res["answer"], api_key=gemini_judge_api_key
                        )
                        time.sleep(0.4)
                    except Exception:
                        pass

                all_records.append({
                    "config": cfg_name,
                    "task_type": row["task_type"],
                    "question": q,
                    "reference_answer": row["answer"],
                    "model_answer": res["answer"],
                    "calc_triggered": res["calc"] if res["calc"] else "-",
                    "rag_used": "Ya" if res["rag"] else "Tidak",
                    "latency_sec": round(latency, 3),
                    "judge_score_1_5": judge_score,
                    **metrics,
                })

    results_df = pd.DataFrame(all_records)

    # ==============================================================================
    # 3. AGREGASI TABEL RINGKASAN & VISUALISASI GRAFIK PUBLIKASI
    # ==============================================================================
    print("\n[4/4] Menyusun tabel ringkasan dan grafik publikasi...")
    summary_rows = []
    for cfg_name, grp in results_df.groupby("config"):
        qa_reason = grp[grp["task_type"].isin(["qa_klinis", "clinical_reasoning"])]
        summary_rows.append({
            "Konfigurasi": cfg_name,
            "ROUGE-L (QA & Reasoning)": round(qa_reason["rouge_l"].mean() * 100, 2),
            "Cosine Sim (QA & Reasoning)": round(qa_reason["cosine_sim"].mean() * 100, 2),
            "Akurasi Tool/Klarifikasi (%)": round(grp["tool_or_clarify_acc"].dropna().mean() * 100, 2),
            "Akurasi Penolakan OOD (%)": round(grp["ood_refusal_acc"].dropna().mean() * 100, 2),
            "Bebas Kebocoran Tag (%)": round(grp["no_tag_leak"].mean() * 100, 2),
            "Skor Klinis Judge (1-5)": round(grp["judge_score_1_5"].dropna().mean(), 2) if grp["judge_score_1_5"].notna().any() else "-",
            "Rata-rata Latensi (detik)": round(grp["latency_sec"].mean(), 2),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("tabel_ablation_summary.csv", index=False)

    with pd.ExcelWriter("hasil_evaluasi_detail.xlsx", engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Ringkasan_Ablation", index=False)
        results_df.to_excel(writer, sheet_name="Detail_Prediksi", index=False)

    # Buat Grafik Perbandingan 4 Konfigurasi (300 DPI)
    plot_cols = [
        "ROUGE-L (QA & Reasoning)",
        "Cosine Sim (QA & Reasoning)",
        "Akurasi Tool/Klarifikasi (%)",
        "Akurasi Penolakan OOD (%)",
    ]
    ax = summary_df.set_index("Konfigurasi")[plot_cols].plot(
        kind="bar", figsize=(11, 5.5), width=0.75, edgecolor="black", linewidth=0.7
    )
    plt.title("Evaluasi Ablation Study: Pengaruh Instruction Fine-Tuning & Agent Harness", fontsize=12, fontweight="bold", pad=14)
    plt.ylabel("Skor / Akurasi (%)", fontsize=10)
    plt.xlabel("Konfigurasi Model", fontsize=10)
    plt.xticks(rotation=0, fontsize=9.5)
    plt.ylim(0, 112)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)

    plt.tight_layout()
    plt.savefig("grafik_ablation_study.png", dpi=300)
    plt.close()

    print("\n================ HASIL EVALUASI ABLATION STUDY ================")
    print(summary_df.to_string(index=False))
    print("===============================================================")
    print("File tersimpan: tabel_ablation_summary.csv, hasil_evaluasi_detail.xlsx, grafik_ablation_study.png")
    return summary_df, results_df
