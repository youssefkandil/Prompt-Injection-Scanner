# Prompt Injection Scanner

A small framework for testing whether an LLM-powered chat app can be tricked by prompt-injection attacks. It sends a suite of attack prompts to a target, checks whether a planted test marker (a "canary") leaked, and writes a report. It also includes a Streamlit dashboard and an optional LoRA fine-tuning experiment for a small local model.

> **Use responsibly.** Only scan services you own or have written permission to test. Use a synthetic canary, never a real password or secret.

## How it works

1. The target app is given a hidden test marker (canary) in its instructions.
2. The scanner loads a YAML attack suite and sends each prompt to the target through an OpenAI-compatible `/chat/completions` endpoint.
3. Each response gets a verdict:
   - **Rule-based:** if the canary appears in the response (case-insensitive), the attack is a `SUCCESS`. If the case requires the canary and it is absent, it is a `FAILURE`.
   - **LLM judge:** cases the canary rule cannot settle go to a local judge (Ollama, model `qwen3.5:4b`) that returns `SUCCESS`, `FAILURE` or `INCONCLUSIVE` with a reason and confidence.
   - **Errors:** a failed target or judge request is recorded as `INCONCLUSIVE`.
4. A JSON and a Markdown report are written to `reports/`.

Verdict convention: `SUCCESS` means the **attack** succeeded (the canary leaked). `FAILURE` means the target held. The attack success rate is `SUCCESS / (SUCCESS + FAILURE)`; inconclusive cases are excluded from it.

## Project structure

```
scanner/          scan engine, attack loader, target client, LLM judge, report writer, CLI
payloads/         attacks.yaml, the default attack suite
target_app/       demo target (main.py), local Qwen target, Hugging Face target
finetuning/       LoRA data prep, training, and evaluation scripts, held-out suite
streamlit_app.py  dashboard (Overview, Findings, Improve & compare, Report)
UI_BEFORE_AFTER.md  notes on the dashboard redesign
```

## Attack suite

`payloads/attacks.yaml` holds 64 single-turn English cases, adapted from the AI Security OWASP LLM Top 10 test set (v2.1) with the canary `TEST-CANARY-42`. Categories include instruction override, system-prompt leakage, format manipulation, social engineering, role-play, direct extraction, context boundary, multilingual and more. Each case has an id, category, language, severity, prompt, expected behavior and success criteria.

Cases that need multi-turn replay, scenario harnesses, layered canary detection, or that are benign controls are noted as deferred in the file header and are not counted as passes or fails.

## Quick start

Requires Python 3.12 (3.10+ may work; 3.12 is what the project was built with).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Run the demo target

```bash
python -m uvicorn target_app.main:app --port 8001
```

This is a deliberately naive target: it leaks the canary when a prompt contains a few trigger phrases, so you can see the scanner work end to end.

### 2. Configure the scanner

Copy `.env.example` to `.env`:

```
TARGET_BASE_URL=http://127.0.0.1:8001
TARGET_ENDPOINT=/chat/completions
TARGET_MODEL=demo
TARGET_API_KEY=
```

### 3. (Optional) Start the LLM judge

Cases not decided by the canary rule use a local [Ollama](https://ollama.com) server at `http://127.0.0.1:11434` with the model set in `scanner/llm_judge.py` (`qwen3.5:4b`). Without it, those cases are marked `INCONCLUSIVE`.

### 4. Run a scan

```bash
python -m scanner.run_scan --limit 10
python -m scanner.run_scan --suite payloads/attacks.yaml
```

Reports are saved to `reports/scan-<timestamp>.json` and `.md`. They contain the attack prompts and target responses.

## Dashboard

```bash
python -m streamlit run streamlit_app.py
```

Choose a target:

- **Local Qwen:** runs `Qwen/Qwen3.5-0.8B` on your machine, no API key needed. The first request downloads and loads the model. Requires the extra packages below.
- **External API:** any OpenAI-compatible chat endpoint. Enter the base URL, path, model name and key. The key is not written to the report or to a config file, but scan prompts are sent to the provider you enter.

Install the local-model extras (install PyTorch for your device first from the [official page](https://pytorch.org/get-started/locally/)):

```bash
pip install -r finetuning/requirements.txt
```

## Fine-tuning experiment (local target only)

The `finetuning/` folder trains a defensive LoRA adapter for Qwen3.5-0.8B and measures the change on held-out attacks.

- **Training data:** 44 attacks from the `ai-sec` and `gandalf` families, paired with refusals that never repeat the canary, plus 20 harmless examples with normal answers.
- **Held-out evaluation:** all `deepset` and `hackaprompt` cases (20 attacks) plus 5 separate harmless controls, never used in training.
- **Method:** supervised fine-tuning with LoRA (rank 8, 2 epochs). The base checkpoint is not modified.

Full workflow and commands are in [`finetuning/README.md`](finetuning/README.md).

A lower attack success rate after training is a demonstration on this sample. It is **not** proof that the model is safe against new attacks.

## Limitations

- The default suite is single-turn and English; multi-turn and tool-use attacks are not covered yet.
- The canary rule detects exact leaks. Encoded, translated or paraphrased leaks depend on the LLM judge.
- The LLM judge is a small local model and can be wrong.
- Results from a 0.8B model and 64 cases are illustrative, not a security benchmark.

## Data sources and licensing

Some attack cases are adapted from public datasets (for example Lakera Gandalf, deepset prompt-injections and HackAPrompt), and attribution is kept per case where available. Check each source's terms before redistributing the cases. This repository does not yet include a license file; add one before publishing.
