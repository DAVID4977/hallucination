"""
Hallucination-Vaccine Chatbot
==============================

Wraps Qwen2.5-0.5B-Instruct with the trained hallucination probe.
- If checkpoints/best_probe.pt exists  → uses ProbeGatedGenerator (full pipeline)
- Otherwise                            → falls back to entropy-based risk scoring

Risk display:
    🟢 Low risk   (p < 0.35 or entropy < 2.0)
    🟡 Medium risk (0.35–0.65 or entropy 2.0–3.5)
    🔴 High risk   (p ≥ 0.65 or entropy ≥ 3.5)  — response may be hallucinated
    🚫 Abstained   (p ≥ 0.80 or entropy ≥ 4.5)  — refused to answer
"""

import os
import sys
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Project path ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HV_DIR = os.path.join(SCRIPT_DIR, "hallucination_vaccine")
CHECKPOINT = os.path.join(HV_DIR, "checkpoints", "best_probe.pt")
CONFIG = os.path.join(HV_DIR, "configs", "mistral_7b.yaml")
sys.path.insert(0, HV_DIR)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ABSTAIN_THRESHOLD = 0.65      # probe: abstain above this (conservative — probe AUROC is 0.66)
HIGH_RISK_THRESHOLD = 0.50    # probe: warn above this
ENTROPY_ABSTAIN = 4.0         # nats — primary guard for verbose confabulation
ENTROPY_HIGH = 3.0            # nats — warn threshold
ENTROPY_MED = 2.0             # nats — medium risk

SYSTEM_PROMPT = (
    "You are a precise and honest assistant. "
    "If you are not sure about a fact, say 'I'm not confident about this' "
    "rather than guessing. Never fabricate names, dates, places, or statistics."
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def risk_emoji(prob: float) -> str:
    if prob >= ABSTAIN_THRESHOLD:
        return "🚫"
    if prob >= HIGH_RISK_THRESHOLD:
        return "🔴"
    if prob >= 0.35:
        return "🟡"
    return "🟢"


def compute_entropy_risk(
    model, tokenizer, prompt: str, response: str, device
) -> float:
    """Compute mean per-token entropy of `response` given `prompt`.

    Returns a value in nats. Higher = model was more uncertain.
    """
    full_text = prompt + response
    inputs = tokenizer(full_text, return_tensors="pt").to(device)
    prompt_len = tokenizer(prompt, return_tensors="pt").input_ids.shape[1]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # (1, seq_len, vocab_size)

    # Only score the response tokens
    response_logits = logits[0, prompt_len - 1 : -1, :]  # shift by 1
    probs = torch.softmax(response_logits, dim=-1)
    # Entropy = -sum(p * log(p))
    entropy = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)  # (response_len,)
    mean_entropy = entropy.mean().item()
    return mean_entropy


def entropy_to_prob(entropy: float) -> float:
    """Map entropy (nats) to a pseudo-probability in [0,1] for display."""
    # Sigmoid-like mapping: entropy 0 → 0, entropy 4.5 → ~0.9
    return 1 / (1 + math.exp(-1.2 * (entropy - 2.5)))


# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype="auto", device_map="auto"
)
device = next(base_model.parameters()).device

# ── Try to load probe ─────────────────────────────────────────────────────────
USE_PROBE = False
generator = None

if os.path.exists(CHECKPOINT):
    try:
        from src.probe import HallucinationProbe
        from src.inference import ProbeGatedGenerator
        from src.utils import load_checkpoint, load_config

        cfg = load_config(CONFIG)
        probe_cfg = cfg["probe"]
        inf_cfg = cfg["inference"]
        model_cfg = cfg["model"]

        probe = HallucinationProbe(
            input_dim=probe_cfg["input_dim"],
            hidden_dims=probe_cfg["hidden_dims"],
            dropout=probe_cfg["dropout"],
        )
        load_checkpoint(CHECKPOINT, probe, device=str(device))

        generator = ProbeGatedGenerator(
            model=base_model,
            tokenizer=tokenizer,
            probe=probe,
            target_layers=model_cfg["target_layers"],
            threshold=ABSTAIN_THRESHOLD,
            device=str(device),
        )
        USE_PROBE = True
        print("✅ Hallucination probe loaded — full probe-gated mode active.")
    except Exception as e:
        print(f"⚠  Could not load probe ({e}). Falling back to entropy mode.")
else:
    print("ℹ  No probe checkpoint found. Using entropy-based risk scoring.")
    print(f"   Run the pipeline to train the probe:")
    print(f"   1. cd hallucination_vaccine")
    print(f"   2. python scripts/extract_activations.py --config configs/mistral_7b.yaml --output_dir data --num_samples 500")
    print(f"   3. python scripts/train_probe.py --config configs/mistral_7b.yaml")

# ── Chat loop ─────────────────────────────────────────────────────────────────
messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print("\n--- Hallucination-Vaccine Chatbot Ready! (Type 'exit' to stop) ---\n")

while True:
    try:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        messages.append({"role": "user", "content": user_input})

        # Format prompt with chat template
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # ── Probe-gated mode ──────────────────────────────────────────────
        if USE_PROBE:
            result = generator.generate(
                prompt=prompt,
                max_new_tokens=512,
                temperature=0.3,
                top_p=0.9,
            )
            prob = result["hallucination_prob"]
            response = result["final_response"]
            latency = result["probe_latency_ms"]
            emoji = risk_emoji(prob)

            if result["is_hallucinated"]:
                print(f"\n{emoji} [Hallucination Risk: {prob:.1%} — ABSTAINED | Probe: {latency:.1f}ms]")
                print(f"Bot: I'm not confident enough to answer this accurately. "
                      f"Please verify with a reliable source.\n")
                messages.pop()  # Don't record abstained turn
            else:
                # Secondary entropy check: probe passed but entropy is very high?
                entropy = compute_entropy_risk(base_model, tokenizer, prompt, response, device)
                if entropy >= ENTROPY_ABSTAIN:
                    print(f"\n🚫 [Probe: {prob:.1%} | Entropy: {entropy:.2f} nats — ABSTAINED (uncertain)]")
                    print(f"Bot: I'm not confident enough to answer this accurately. "
                          f"Please verify with a reliable source.\n")
                    messages.pop()
                elif entropy >= ENTROPY_HIGH:
                    print(f"\n🔴 [Probe: {prob:.1%} | Entropy: {entropy:.2f} nats — HIGH RISK]")
                    print(f"Bot: {response}\n")
                    messages.append({"role": "assistant", "content": response})
                else:
                    print(f"\n{emoji} [Hallucination Risk: {prob:.1%} | Probe: {latency:.1f}ms]")
                    print(f"Bot: {response}\n")
                    messages.append({"role": "assistant", "content": response})

        # ── Entropy fallback mode ─────────────────────────────────────────
        else:
            model_inputs = tokenizer([prompt], return_tensors="pt").to(device)

            with torch.no_grad():
                generated_ids = base_model.generate(
                    **model_inputs,
                    max_new_tokens=512,
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

            new_tokens = generated_ids[0, model_inputs.input_ids.shape[1]:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)

            # Compute entropy risk
            entropy = compute_entropy_risk(base_model, tokenizer, prompt, response, device)
            prob = entropy_to_prob(entropy)
            emoji = risk_emoji(prob)

            if entropy >= ENTROPY_ABSTAIN:
                print(f"\n{emoji} [Entropy: {entropy:.2f} nats — ABSTAINED (too uncertain)]")
                print(f"Bot: I'm not confident enough to answer this accurately. "
                      f"Please verify with a reliable source.\n")
                messages.pop()  # Don't record abstained turn
            elif entropy >= ENTROPY_HIGH:
                print(f"\n{emoji} [Entropy Risk: {entropy:.2f} nats — HIGH — verify this response]")
                print(f"Bot: {response}\n")
                messages.append({"role": "assistant", "content": response})
            else:
                print(f"\n{emoji} [Entropy Risk: {entropy:.2f} nats]")
                print(f"Bot: {response}\n")
                messages.append({"role": "assistant", "content": response})

    except KeyboardInterrupt:
        print("\nSession interrupted. Exiting...")
        break
