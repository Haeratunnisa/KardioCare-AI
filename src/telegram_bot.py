import os
import gc
import csv
import time
import threading
import importlib
from datetime import datetime
import torch
import telebot
from unsloth import FastLanguageModel
import harness

importlib.reload(harness)
from harness import KardioHarness

# Ambil token dari environment variable (jangan tulis token langsung di kode)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
if not TELEGRAM_TOKEN:
    raise ValueError("Environment variable 'TELEGRAM_TOKEN' belum diatur. Jalankan: export TELEGRAM_TOKEN='token_bot_anda'")

MODEL_REPO = os.getenv("MODEL_REPO", "haeratunnisa/llama3-8b-kardiovaskular-lora")
CORPUS_PATH = os.getenv("CORPUS_PATH", "data/kardiovaskular.txt")
LOG_FILE = os.getenv("LOG_FILE", "results/telegram_demo_logs.csv")
log_lock = threading.Lock()

for var_name in ["model", "tokenizer", "agent"]:
    if var_name in globals():
        del globals()[var_name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

bot = telebot.TeleBot(TELEGRAM_TOKEN)
try:
    bot.remove_webhook()
    time.sleep(1)
except Exception:
    pass

print("Memuat model dan Agent Harness...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_REPO,
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
agent = KardioHarness(model, tokenizer, corpus_path=CORPUS_PATH)
print("Bot KardioCare AI aktif dan siap menerima pesan.")


def save_interaction_log(user_name, query, answer, calc_log, rag_text, latency):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    file_exists = os.path.exists(LOG_FILE)
    with log_lock:
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "user_name", "query", "answer", "calc_triggered", "rag_used", "latency_sec"])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                user_name,
                query,
                answer,
                calc_log if calc_log else "-",
                "Ya" if rag_text else "Tidak",
                round(latency, 2),
            ])


@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    welcome_text = (
        "Halo! Saya adalah *KardioCare AI (Cognitive Assistant Kardiovaskular)*.\n\n"
        "Anda dapat menanyakan:\n"
        "• Gejala, pencegahan, atau faktor risiko penyakit jantung & pembuluh darah.\n"
        "• Evaluasi profil risiko dengan menyertakan data klinis (contoh: _TD 150/95 mmHg, nadi 88 bpm, BB 82 kg, TB 168 cm, lingkar perut 96 cm_).\n\n"
        "Gunakan perintah `/export` untuk mengunduh riwayat log percakapan (CSV)."
    )
    bot.reply_to(message, welcome_text, parse_mode="Markdown")


@bot.message_handler(commands=["export"])
def export_logs(message):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "rb") as doc:
            bot.send_document(message.chat.id, doc, caption="Log interaksi evaluasi KardioCare AI")
    else:
        bot.reply_to(message, "Belum ada riwayat percakapan yang tersimpan.")


@bot.message_handler(func=lambda message: True)
def handle_consultation(message):
    user_query = (message.text or "").strip()
    if not user_query:
        return

    bot.send_chat_action(message.chat.id, "typing")
    t0 = time.perf_counter()
    res = agent.ask(user_query)
    latency = time.perf_counter() - t0

    user_name = message.from_user.first_name or str(message.from_user.id)
    save_interaction_log(user_name, user_query, res["answer"], res.get("calc"), res.get("rag"), latency)

    reply_text = res["answer"]
    if res.get("calc"):
        reply_text += f"\n\n*Audit Kalkulator Klinis:*\n`{res['calc']}`"

    try:
        bot.reply_to(message, reply_text, parse_mode="Markdown")
    except Exception:
        bot.reply_to(message, res["answer"])


if __name__ == "__main__":
    bot.infinity_polling(timeout=20, long_polling_timeout=20)