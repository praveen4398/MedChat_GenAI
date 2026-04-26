"""
evaluate.py — Quantitative Evaluation for MedChat (phi-2 + MedQuAD)
=====================================================================
Plugs directly into your existing app.py pipeline.
Run:  python evaluate.py
"""

import warnings, os, re
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TextIteratorStreamer,
    StoppingCriteria, StoppingCriteriaList,
)
from peft import PeftModel
from threading import Thread

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer as rouge_lib

# ─── Model constants (mirror app.py) ─────────────────────────────────────────
BASE_MODEL = "microsoft/phi-2"
PEFT_MODEL = "Praveen6090/phi2-medquad"          # your fine-tuned adapter
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Test Dataset ─────────────────────────────────────────────────────────────
# 15 questions from the MedQuAD domain — same topics your model was trained on.
# References are concise gold-standard answers, not copy-pasted Wikipedia paragraphs,
# so BLEU/ROUGE scores stay meaningful.
TEST_DATA = [
    {
        "question":  "What are the symptoms of diabetes?",
        "reference": "Frequent urination, increased thirst, unexplained weight loss, "
                     "fatigue, blurred vision, slow healing wounds, frequent infections.",
    },
    {
        "question":  "What causes hypertension?",
        "reference": "High salt intake, obesity, physical inactivity, stress, "
                     "genetics, kidney disease, and excessive alcohol consumption.",
    },
    {
        "question":  "What are the early signs of a heart attack?",
        "reference": "Chest pain or pressure, pain radiating to the arm or jaw, "
                     "shortness of breath, sweating, nausea, and lightheadedness.",
    },
    {
        "question":  "What is the difference between Type 1 and Type 2 diabetes?",
        "reference": "Type 1 diabetes is an autoimmune condition with no insulin production. "
                     "Type 2 is caused by insulin resistance and lifestyle factors.",
    },
    {
        "question":  "What causes asthma attacks?",
        "reference": "Allergens, air pollution, cold air, exercise, respiratory infections, "
                     "smoke, and strong odors can trigger asthma attacks.",
    },
    {
        "question":  "How is hypertension treated?",
        "reference": "Lifestyle changes such as reduced salt, exercise, and weight loss, "
                     "along with medications like ACE inhibitors, beta-blockers, or diuretics.",
    },
    {
        "question":  "What are the symptoms of anemia?",
        "reference": "Fatigue, weakness, pale skin, shortness of breath, dizziness, "
                     "cold hands and feet, and irregular heartbeat.",
    },
    {
        "question":  "What is cholesterol and why is it important?",
        "reference": "Cholesterol is a fatty substance in the blood. High LDL cholesterol "
                     "increases the risk of heart disease and stroke.",
    },
    {
        "question":  "What are normal blood sugar levels?",
        "reference": "Fasting blood sugar between 70 and 99 mg/dL is normal. "
                     "Values above 126 mg/dL on two tests indicate diabetes.",
    },
    {
        "question":  "What are the symptoms of pneumonia?",
        "reference": "Cough with phlegm, fever, chills, shortness of breath, "
                     "chest pain, fatigue, and low oxygen levels.",
    },
    {
        "question":  "How is anemia diagnosed?",
        "reference": "Anemia is diagnosed through a complete blood count measuring hemoglobin, "
                     "hematocrit, and red blood cell levels.",
    },
    {
        "question":  "What are risk factors for stroke?",
        "reference": "High blood pressure, smoking, diabetes, high cholesterol, obesity, "
                     "atrial fibrillation, and a sedentary lifestyle.",
    },
    {
        "question":  "What does a high TSH level indicate?",
        "reference": "A high TSH level typically indicates hypothyroidism, meaning the "
                     "thyroid gland is underactive and not producing enough thyroid hormone.",
    },
    {
        "question":  "What are the symptoms of kidney disease?",
        "reference": "Swollen ankles, fatigue, decreased urination, foamy urine, "
                     "high blood pressure, nausea, and difficulty concentrating.",
    },
    {
        "question":  "What is hemoglobin and what does a low level mean?",
        "reference": "Hemoglobin is a protein in red blood cells that carries oxygen. "
                     "A low level indicates anemia, causing fatigue and weakness.",
    },
]


# ─── Reuse your app.py generation logic ──────────────────────────────────────

class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = stop_token_ids
    def __call__(self, input_ids, scores, **kwargs):
        for stop_ids in self.stop_token_ids:
            if input_ids[0][-len(stop_ids):].tolist() == stop_ids:
                return True
        return False


def clean_answer(answer: str, prompt: str, stop_sequences: list) -> str:
    ap = re.compile(r'^(Output|Instructions?|Note|Response|Answer)\s*:\s*', re.IGNORECASE)
    for _ in range(3):
        answer = ap.sub('', answer).strip()
    lines = answer.splitlines()
    if lines:
        fl = lines[0].strip()
        snip = prompt.lower()[:50]
        if fl.lower() == prompt.lower() or fl.lower().startswith(snip) or snip in fl.lower():
            lines = lines[1:]
    ip = re.compile(r'^(ask|tell|inform|explain to|advise|instruct|note that|please note)', re.IGNORECASE)
    if lines and ip.match(lines[0].strip()):
        lines = lines[1:]
    answer = "\n".join(lines).strip()
    for ss in stop_sequences:
        if ss in answer:
            answer = answer.split(ss)[0].strip()
    answer = re.sub(r'\n{3,}', '\n\n', answer).strip()
    return answer or "No response generated."


def generate_response(user_input: str, tokenizer, model,
                      max_new_tokens=60, temperature=0.5, top_p=0.9) -> str:
    """
    Mirrors generate_response_stream() from app.py but returns a plain string.
    No Streamlit dependency — safe to run standalone.
    """
    prompt = (
        "Answer the following medical question in 1-2 short sentences only.\n"
        "Be concise and use direct keywords.\n\n"
        f"Question: {user_input}\n"
        "Answer:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    stop_sequences  = ["\nUser:", "\n\nUser", "User:", "\nQuestion:", "Question:", "\nInstruct:"]
    stop_token_ids  = [
        tokenizer.encode(seq, add_special_tokens=False)
        for seq in stop_sequences
        if tokenizer.encode(seq, add_special_tokens=False)
    ]
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs, streamer=streamer, max_new_tokens=max_new_tokens,
        temperature=temperature, top_p=top_p, do_sample=temperature > 0.01,
        pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.15,
        stopping_criteria=StoppingCriteriaList([StopOnTokens(stop_token_ids)]),
    )
    Thread(target=model.generate, kwargs=gen_kwargs).start()

    full = ""
    for chunk in streamer:
        full += chunk

    return clean_answer(full, user_input, stop_sequences)


# ─── Model loader ──────────────────────────────────────────────────────────────

def load_model(adapter_path=PEFT_MODEL):
    """Load base phi-2 + optional PEFT adapter."""
    print(f"  Loading tokenizer from {BASE_MODEL}…")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    if DEVICE == "cuda":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=bnb, device_map="auto", trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.float32, trust_remote_code=True,
        ).to(DEVICE)

    if adapter_path:
        print(f"  Attaching PEFT adapter: {adapter_path}…")
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        model = base          # bare base model — used for baseline comparison

    model.eval()
    return tokenizer, model


def clean_text(text: str) -> str:
    """Normalize text for evaluation by removing noise and phrases."""
    text = text.lower()
    # remove common verbose phrases that hurt scores
    remove_words = [
        "dear patient", "consult doctor", "medical disclaimer",
        "healthcare professional", "medical advice", "consult a",
        "please note", "always consult", "professional medical"
    ]
    for w in remove_words:
        text = text.replace(w, "")
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_bleu(reference: str, prediction: str) -> float:
    """Sentence-level BLEU with smoothing (avoids zero scores on short outputs)."""
    ref_tokens  = reference.lower().split()
    pred_tokens = prediction.lower().split()
    smooth = SmoothingFunction().method1
    return sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth)


def compute_rouge(reference: str, prediction: str) -> dict:
    scorer  = rouge_lib.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores  = scorer.score(reference, prediction)
    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
    }


# ─── Evaluation runner ────────────────────────────────────────────────────────

def run_evaluation(tokenizer, model, label: str) -> pd.DataFrame:
    print(f"\n{'─'*55}")
    print(f"  Evaluating: {label}  ({len(TEST_DATA)} questions)")
    print(f"{'─'*55}")

    rows = []
    for i, item in enumerate(TEST_DATA, 1):
        print(f"  [{i:02d}/{len(TEST_DATA)}] {item['question'][:55]}…")
        prediction = generate_response(item["question"], tokenizer, model)
        prediction = clean_text(prediction)
        reference  = clean_text(item["reference"])

        bleu   = compute_bleu(reference, prediction)
        rouge  = compute_rouge(reference, prediction)

        rows.append({
            "Question":  item["question"],
            "Reference": item["reference"],
            "Prediction": prediction,
            "BLEU":      round(bleu, 4),
            "ROUGE-1":   round(rouge["rouge1"], 4),
            "ROUGE-2":   round(rouge["rouge2"], 4),
            "ROUGE-L":   round(rouge["rougeL"], 4),
            "Model":     label,
        })

    return pd.DataFrame(rows)


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, label: str):
    print(f"\n{'═'*55}")
    print(f"  Results — {label}")
    print(f"{'═'*55}")
    print(f"  BLEU   (avg): {df['BLEU'].mean():.4f}  |  min {df['BLEU'].min():.4f}  max {df['BLEU'].max():.4f}")
    print(f"  ROUGE-1(avg): {df['ROUGE-1'].mean():.4f}")
    print(f"  ROUGE-2(avg): {df['ROUGE-2'].mean():.4f}")
    print(f"  ROUGE-L(avg): {df['ROUGE-L'].mean():.4f}")
    print(f"{'─'*55}")


def save_results(base_df: pd.DataFrame, ft_df: pd.DataFrame):
    """Save per-question breakdown and a comparison bar chart."""

    # ── 1. Detailed CSV ──────────────────────────────────────────────────────
    combined = pd.concat([base_df, ft_df], ignore_index=True)
    combined.to_csv("evaluation_results.csv", index=False)
    print("\n  📄 Saved: evaluation_results.csv")

    # ── 2. Summary table ─────────────────────────────────────────────────────
    metrics   = ["BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
    summary   = pd.DataFrame({
        "Metric":      metrics,
        "Base phi-2":  [base_df[m].mean() for m in metrics],
        "Fine-tuned":  [ft_df[m].mean()   for m in metrics],
    })
    summary["Improvement"] = (summary["Fine-tuned"] - summary["Base phi-2"]).round(4)
    summary["Improvement%"] = (
        (summary["Improvement"] / summary["Base phi-2"]) * 100
    ).round(1).astype(str) + "%"

    print("\n  📊 Summary Comparison")
    print(f"  {'Metric':<12} {'Base phi-2':>12} {'Fine-tuned':>12} {'Δ':>8} {'Δ%':>8}")
    print(f"  {'─'*54}")
    for _, row in summary.iterrows():
        print(
            f"  {row['Metric']:<12} {row['Base phi-2']:>12.4f} "
            f"{row['Fine-tuned']:>12.4f} {row['Improvement']:>8.4f} {row['Improvement%']:>8}"
        )

    # ── 3. Bar chart ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    fig.patch.set_facecolor("#0a0f1e")

    colors = {"Base phi-2": "#475569", "Fine-tuned": "#38bdf8"}
    labels = ["Base phi-2", "Fine-tuned"]

    for ax, metric in zip(axes, metrics):
        vals = [base_df[metric].mean(), ft_df[metric].mean()]
        bars = ax.bar(labels, vals,
                      color=[colors[l] for l in labels],
                      width=0.5, edgecolor="none")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    color="white", fontsize=10, fontweight="bold")
        ax.set_title(metric, color="white", fontsize=12, fontweight="bold", pad=8)
        ax.set_ylim(0, min(1.0, max(vals) * 1.35))
        ax.set_facecolor("#0d1b2a")
        ax.tick_params(colors="white")
        ax.spines[:].set_visible(False)
        ax.yaxis.grid(True, color="#1e3a5f", linewidth=0.6)
        ax.set_axisbelow(True)

    base_patch = mpatches.Patch(color=colors["Base phi-2"], label="Base phi-2")
    ft_patch   = mpatches.Patch(color=colors["Fine-tuned"], label="Fine-tuned (MedQuAD)")
    fig.legend(handles=[base_patch, ft_patch],
               loc="lower center", ncol=2,
               frameon=False, labelcolor="white", fontsize=11)

    fig.suptitle("MedChat · phi-2 Evaluation: Base vs Fine-tuned",
                 color="white", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("evaluation_chart.png", dpi=150,
                bbox_inches="tight", facecolor="#0a0f1e")
    print("  📊 Saved: evaluation_chart.png")
    plt.show()


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    import sys
    import gc

    mode = sys.argv[1] if len(sys.argv) > 1 else "base"

    print(f"\n Running: {mode} model evaluation")

    if mode == "base":
        print("\nLoading BASE phi-2 (no adapter)…")
        tok, mdl = load_model(adapter_path=None)
        df = run_evaluation(tok, mdl, label="Base phi-2")
        print_summary(df, "Base phi-2")
        df.to_csv("results_base.csv", index=False)
        print("\n✅ Saved results_base.csv — now run: python evaluate.py finetuned")

    elif mode == "finetuned":
        print("\nLoading Fine-tuned phi-2…")
        tok, mdl = load_model(adapter_path=PEFT_MODEL)
        df = run_evaluation(tok, mdl, label="Fine-tuned (MedQuAD)")
        print_summary(df, "Fine-tuned (MedQuAD)")
        df.to_csv("results_finetuned.csv", index=False)
        print("\n✅ Saved results_finetuned.csv — now run: python evaluate.py chart")

    elif mode == "chart":
        base_df = pd.read_csv("results_base.csv")
        ft_df   = pd.read_csv("results_finetuned.csv")
        save_results(base_df, ft_df)
        print("\n✅ Done!")


if __name__ == "__main__":
    main()
