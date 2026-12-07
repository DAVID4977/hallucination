# 🛡️ Hallucination-Vaccine Chatbot

**An LLM chatbot that knows when it doesn't know.**

A conversational AI wrapped around **Qwen2.5-0.5B-Instruct** that scores every response for hallucination risk in real time — and **abstains** rather than making things up when it's uncertain.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-orange?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.x-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- 🧠 **Two-layer risk detection** — a trained hallucination probe (if available) combined with per-token **entropy scoring** as a secondary guard
- 🚦 **Live risk indicator** on every response, with latency reported in milliseconds
- 🙅 **Abstention** — when risk is high, the bot refuses to answer instead of confabulating
- 🔁 **Graceful fallback** — works out of the box with entropy-only scoring; upgrades automatically when a probe checkpoint is present
- 💬 **Honest system prompt** — the model is instructed to admit uncertainty rather than guess

## 🚦 Risk Indicators

| Indicator | Meaning |
|-----------|---------|
| 🟢 Low | Model is confident — safe to trust |
| 🟡 Medium | Some uncertainty — worth a quick check |
| 🔴 High | Likely hallucination — verify before using |
| 🚫 Abstained | Too uncertain — the bot refused to answer |

## 🚀 Quick Start

```bash
# 1. Create a virtual environment
python3.11 -m venv .env
source .env/bin/activate

# 2. Install dependencies
pip install torch transformers accelerate

# 3. Run the chatbot
python model.py
```

Then just chat:

```
You: Who wrote the novel "1984"?
🟢 [Hallucination Risk: 12.4% | Probe: 0.8ms]
Bot: "1984" was written by George Orwell, published in 1949.

You: What did Einstein win the 1921 Nobel Prize for?
🟢 [Hallucination Risk: 8.1%]
Bot: Einstein won the 1921 Nobel Prize in Physics for his discovery of the law of the photoelectric effect.

You: What are the exact GPS coordinates of the lost city of Atlantis?
🚫 [Hallucination Risk: 87.3% — ABSTAINED]
Bot: I'm not confident enough to answer this accurately. Please verify with a reliable source.
```

Type `exit`, `quit`, or `q` to stop.

## 🔬 How It Works

```
User prompt
    │
    ▼
Qwen2.5-0.5B-Instruct ──► candidate response
    │
    ├─► Hallucination Probe (trained classifier on hidden activations)
    │       └─► hallucination probability p
    │
    └─► Mean per-token entropy of the response
            └─► uncertainty in nats
    │
    ▼
Risk policy
    ├─ p ≥ 0.65  or entropy ≥ 4.0 → 🚫 ABSTAIN
    ├─ p ≥ 0.50  or entropy ≥ 3.0 → 🔴 HIGH RISK (show with warning)
    ├─ p ≥ 0.35  or entropy ≥ 2.0 → 🟡 MEDIUM
    └─ otherwise                  → 🟢 LOW
```

The probe mode activates automatically when `hallucination_vaccine/checkpoints/best_probe.pt` exists. Without it, the bot runs purely on entropy scoring — no extra setup required.

### Entropy scoring

For each token the model generates, we compute the Shannon entropy of its predicted distribution:

$$H = -\sum_{v} p_v \log p_v$$

A confident model concentrates probability on few tokens (low entropy). A model that is **making things up** spreads probability across many plausible-sounding tokens (high entropy). The mean over the response gives a robust uncertainty signal.

## ⚙️ Configuration

Key thresholds in `model.py`:

| Constant | Default | Purpose |
|----------|---------|---------|
| `ABSTAIN_THRESHOLD` | 0.65 | Probe score at which to refuse answering |
| `HIGH_RISK_THRESHOLD` | 0.50 | Probe score at which to warn |
| `ENTROPY_ABSTAIN` | 4.0 nats | Entropy at which to refuse |
| `ENTROPY_HIGH` | 3.0 nats | Entropy warning level |
| `ENTROPY_MED` | 2.0 nats | Entropy medium-risk level |

## 📁 Project Structure

```
hallucination/
├── model.py      # Chatbot: probe-gated generation + entropy fallback
├── .gitignore    # Excludes venv, caches, and build artifacts
└── README.md     # You are here
```

## 🗺️ Roadmap

- [ ] Include the full `hallucination_vaccine` training pipeline (activation extraction, probe training, evaluation)
- [ ] Support for larger backbones (Mistral-7B config already scaffolded)
- [ ] Streaming responses with live risk meter
- [ ] Web UI

## 📜 License

MIT — use it, break it, improve it.

---

> *"The first principle is that you must not fool yourself — and you are the easiest person to fool."* — Richard Feynman
