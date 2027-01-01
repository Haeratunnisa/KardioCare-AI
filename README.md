# KardioCare AI: Aligning Quantized Large Language Models through Low-Rank Adaptation with a Deterministic Agent Harness for Cardiovascular Consultation

[![DOI](https://shields.io)](https://doi.org)
[![Hugging Face](https://shields.io)](https://huggingface.co)
[![License: MIT](https://shields.io)](LICENSE)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Framework: Unsloth](https://shields.io)](https://github.com)

Official implementation, dataset artifacts, and evaluation scripts for **KardioCare AI**—a hybrid expert system architecture that decouples probabilistic linguistic reasoning (*Llama-3-8B-Instruct* fine-tuned via 4-bit QLoRA) from deterministic retrieval, clinical vital-sign calculation, and output syntax sanitization (*Agent Harness*).

---

## Key Features & Architecture

1. **Parameter-Efficient Instruction Fine-Tuning (`IFT LLM`):**
   * **Backbone:** `Llama-3-8B-Instruct` (4-bit quantized, `max_seq_length = 2048`) trained via Low-Rank Adaptation (LoRA) using the *Unsloth* optimization framework.
   * **Multi-Task Alignment:** Trained across 453 stratified dialogue samples (`385` training / `68` testing) covering cardiovascular education (`qa_klinis`), symptom triage (`clinical_reasoning`), missing-data clarification, structured tool invocation (`harness_tool_atau_klarifikasi`), and out-of-domain refusal (`ood_refusal`).

2. **Deterministic Orchestration Layer (`KardioHarness`):**
   * **Conditional TF-IDF RAG Retriever:** Uses a vital-sign keyword gate (`_has_clinical_vitals`) to inject *Top-2* guideline chunks (cosine similarity >= 0.08) only when educational or symptom context is needed.
   * **Deterministic Clinical Calculator (`hitung_profil_kardiovaskular`):** Computes exact clinical classifications across four physiological and anthropometric indicators:
     * **Blood Pressure:** Normal (< 120/80 mmHg), Pre-hypertension (120–139 / 80–89 mmHg), and Hypertension (>= 140/90 mmHg).
     * **Rate Pressure Product (RPP):** `RPP = (HR * SBP) / 1000` (Safe: 7–10, Elevated: > 10).
     * **Asia-Pacific Body Mass Index (BMI):** Normal (< 23.0 kg/m²), Overweight (23.0–24.9 kg/m²), and Obesity (>= 25.0 kg/m²).
     * **Central Obesity:** Waist circumference thresholds (> 90 cm for males, > 80 cm for females).
   * **Output Interceptor & Syntax Sanitizer:** Captures `<tool_call>` payloads, strips raw JSON/XML formatting tags (`0.00%` interface leakage), and appends an auditable clinical summary.

3. **Interactive Deployment:**
   * Deployed as a real-time Telegram consultation assistant (`telegram_bot.py`) with automated CSV interaction logging and `/export` log retrieval.

---

## Repository Structure

```text
KardioCare-AI/
├── data/
│   ├── kardiovaskular.txt          # Deduplicated clinical guideline corpus (1,339 sentences)
│   ├── dataset_ift_train.jsonl     # Stratified training split (385 samples)
│   └── dataset_ift_test.jsonl      # Stratified held-out test split (68 samples)
├── src/
│   ├── harness.py                  # KardioHarness orchestration, conditional RAG & clinical calculator
│   ├── evaluate_ablation.py        # 2x2 factorial ablation runner & automated metrics
│   └── telegram_bot.py             # Live Telegram bot interface & interaction logger
├── results/
│   ├── tabel_ablation_summary.csv  # Aggregated 2x2 ablation metrics
│   ├── hasil_evaluasi_detail.xlsx  # Granular 272-run evaluation logs
│   └── telegram_demo_logs.csv      # 12 end-to-end live deployment logs
├── figures/
│   ├── Fig1_Research_Framework.png
│   ├── Fig2_System_Architecture.png
│   └── Fig3_Ablation_Study_Results.png
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Quantitative Benchmark Results (2×2 Ablation Study)

Evaluated across **68 held-out test samples** (`68 × 4 = 272` total inference runs) at `temperature = 0.1`:

| System Configuration | ROUGE-L (%) | Cosine Sim. (%) | Tool/Clarify Acc. (%) | OOD Refusal (%) | Tag-Free Rate (%) [Leakage] | Clinical Judge (1–5) | Avg. Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Base_LLM` (No IFT, No Harness) | 13.49 | 29.17 | **58.82** | 100.00 | 75.00 [25.00%] | 3.29 | 16.46 |
| `2_Base_Harness` (No IFT + Harness) | 21.41 | **38.82** | 29.41 | 100.00 | 98.53 [1.47%] | 3.39 | 16.12 |
| `3_IFT_Only` (LoRA Only, No Harness) | 20.47 | 29.38 | **58.82** | 100.00 | 94.12 [5.88%] | **3.49** | 6.77 |
| **`4_IFT_Harness` (Proposed)** | **25.31** | 34.24 | 47.06 | **100.00** | **100.00 [0.00%]** | 3.40 | **6.34** |

* **End-to-End Live Deployment (Telegram):** Achieved an overall mean latency of **5.92 s** across 12 live consultation scenarios (`5.07 s` for 1-stage educational/triage queries; `7.83 s` for 2-stage calculator-assisted queries) with **0.00% raw syntax leakage**.

---

## Installation & Quick Start

### 1. Environment Setup
Requires Python 3.10+ and an NVIDIA GPU (CUDA-enabled, e.g., Tesla T4 16GB).

```bash
git clone https://github.com
cd KardioCare-AI
pip install -r requirements.txt
```

### 2. Running the 2×2 Ablation Evaluation
To reproduce the 272-run evaluation benchmark:

```bash
python src/evaluate_ablation.py
```
*(Optional: Set the `GEMINI_API_KEY` environment variable if enabling automated LLM-as-a-Judge scoring).*

### 3. Launching the Telegram Bot
Set your Telegram Bot token securely as an environment variable before running the bot:

```bash
export TELEGRAM_TOKEN="your_botfather_token_here"
python src/telegram_bot.py
```

---

## Data & Model Weights Availability
* **Dataset & Evaluation Artifacts (Mendeley Data):** Hairatunnisa (2026), *"Indonesian Cardiovascular Medical Text Corpus"*, Mendeley Data, V1, [https://doi.org/10.17632/452m2f3xps.1](https://doi.org/10.17632/452m2f3xps.1)
* **Fine-Tuned LoRA Adapter Weights (Hugging Face):** [haeratunnisa/llama3-8b-kardiovaskular-lora](https://huggingface.co/haeratunnisa/llama3-8b-kardiovaskular-lora)

---

## License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
