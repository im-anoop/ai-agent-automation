# 🧠 Lesson 03 — Generation Configuration

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-API-4285F4) ![Phase](https://img.shields.io/badge/Phase_02-LLM_Fundamentals-blue) ![Level](https://img.shields.io/badge/Level-Beginner-green)

> **AI Agent Development Journey** · Python + Google Gen AI SDK
>
> **Goal:** Control model generation and build a configurable AI playground.

## 📊 Learning dashboard

| Lesson | Topic | Status |
|---|---|---|
| 01 | [API fundamentals and response processing](LESSON-01.md) | ✅ Covered |
| 02 | [System instructions and prompt engineering](LESSON-02.md) | ✅ Covered |
| 03 | [Generation configuration](LESSON-03.md) | 📖 Revision |
| 04 | [Tokens and API costs](LESSON-04.md) | ✅ Covered |
| 05 | [Structured JSON and Pydantic](LESSON-05.md) | ✅ Covered |
| 06 | [Streaming responses](LESSON-06.md) | ✅ Covered |
| 07 | [Exception handling and retries](LESSON-07.md) | ⏳ Upcoming |

**Course coverage:** 6 of 7 fundamentals lessons presented. Exercise completion is tracked separately.

## 📚 Table of contents

- [Setup](#setup)
- [Learning objectives](#learning-objectives)
- [Generation configuration fundamentals](#generation-configuration-fundamentals)
- [Practical implementations](#practical-implementations)
- [Finish reasons and debugging](#finish-reasons-and-debugging)
- [Revision cheat sheet](#revision-cheat-sheet)
- [Practical assignment](#practical-assignment)
- [Learning checklist](#learning-checklist)
- [References and next steps](#references-and-next-steps)

## Setup

In the VS Code PowerShell terminal, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install google-genai python-dotenv
pip freeze > requirements.txt
```

Create `.env` with `GEMINI_API_KEY=your_key_here`. Add `.env`, `.venv/` and `__pycache__/` to `.gitignore`. If the environment already exists, reuse it. The model identifier below is the one used in our learning project; availability depends on your account and SDK.

## Learning objectives

Understand generation configuration, temperature, top-p, top-k, output token limits, stop sequences and finish reasons. Build configurable AI applications.

## Generation configuration fundamentals

Models generate tokens autoregressively: each new token is conditioned on previous tokens and input. Sampling settings influence which token is selected; they do not guarantee factual accuracy.

```mermaid
flowchart LR
    A[Prompt and previous tokens] --> B[Model token probabilities]
    B --> C[Sampling configuration]
    C --> D[Select next token]
    D --> E{Stop condition?}
    E -->|No| A
    E -->|Yes| F[Final response]
```

| Setting | Purpose | Important caveat |
|---|---|---|
| `temperature` | Adjust sampling randomness | Zero is not guaranteed deterministic |
| `top_p` | Sample from a cumulative probability mass | Smaller values narrow choices |
| `top_k` | Restrict to K likely tokens | Not supported by every model |
| `max_output_tokens` | Limit generation budget | Thinking may consume budget |
| `stop_sequences` | Stop at matching strings | May cut output prematurely |
| `candidate_count` | Request multiple candidates | Model support and costs vary |

### Temperature and sampling

For illustration, a low temperature may favor predictable phrasing, while a higher temperature may increase variety. For Gemini 3-series models, start with the model default, particularly for reasoning tasks; changing sampling settings may degrade performance. Values 0–2 are used as learning examples, not a guarantee of support for every model.

Top-p example: probabilities 0.50, 0.30, 0.15, 0.05. At top-p 0.8 the first two tokens form the illustrative nucleus. Top-k 2 would retain the two highest-probability tokens regardless of cumulative mass. Actual implementation details vary.

## Practical implementations

### `06_generation_config.py`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load the API key from .env; never hardcode secrets.
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing")

# Create a reusable SDK client.
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"

# Compare sampling settings using the same prompt.
prompt = "Explain dependency injection with a practical example."
for temperature in [0.2, 1.0, 1.5]:
    config = types.GenerateContentConfig(temperature=temperature, max_output_tokens=2048)
    response = client.models.generate_content(model=MODEL, contents=prompt, config=config)
    print(f"\nTemperature: {temperature}\n", response.text)

# Compare output budgets. Small budgets can truncate the answer.
for limit in [100, 500, 2000]:
    config = types.GenerateContentConfig(max_output_tokens=limit)
    response = client.models.generate_content(model=MODEL, contents=prompt, config=config)
    print(f"\nOutput limit: {limit}\n", response.text)
    if response.candidates:
        print("Finish reason:", response.candidates[0].finish_reason)
```

Run: `python 01_basics/06_generation_config.py`

### `07_ai_playground.py`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load the API key from .env; never hardcode secrets.
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing")

# Create a reusable SDK client.
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = "You are a helpful AI technical assistant. Provide accurate, structured responses."

while True:
    # STEP 1: Read and validate the prompt.
    prompt = input("Ask AI (exit to quit): ").strip()
    if prompt.lower() == "exit":
        break
    if not prompt:
        continue

    # STEP 2: Read settings; blank input selects a default.
    try:
        temperature = float(input("Temperature (0-2) [1.0]: ") or "1.0")
        top_p = float(input("Top P (0-1) [0.95]: ") or "0.95")
        max_tokens = int(input("Max output tokens [2048]: ") or "2048")
    except ValueError:
        print("Enter valid numeric settings.")
        continue

    # STEP 3: Check local constraints before calling the API.
    if not (0 <= temperature <= 2 and 0 < top_p <= 1 and max_tokens > 0):
        print("Settings outside permitted playground ranges.")
        continue

    # STEP 4: Construct the request configuration.
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_tokens
    )
    # STEP 5: Generate the complete response.
    response = client.models.generate_content(model=MODEL, contents=prompt, config=config)

    # STEP 6: Display settings, response and metadata.
    print(f"Temperature={temperature}, Top P={top_p}, Max tokens={max_tokens}")
    print(response.text or "No visible text")
    if response.candidates:
        print("Finish reason:", response.candidates[0].finish_reason)
    usage = response.usage_metadata
    if usage:
        print("Input:", usage.prompt_token_count)
        print("Output:", usage.candidates_token_count)
        print("Total:", usage.total_token_count)
```

Run: `python 01_basics/07_ai_playground.py`

### `08_multi_mode_assistant.py`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load the API key from .env; never hardcode secrets.
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing")

# Create a reusable SDK client.
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"

# Store each mode's behavior and settings in one dictionary.
AI_MODES = {
    "1": {"name": "Technical Assistant", "system_instruction": "Explain technical concepts accurately.", "temperature": 1.0, "max_output_tokens": 2048},
    "2": {"name": "Creative Writer", "system_instruction": "Write imaginative original content.", "temperature": 1.5, "max_output_tokens": 2048},
    "3": {"name": "Content Validator", "system_instruction": "Review supplied content for errors; preserve meaning.", "temperature": 0.3, "max_output_tokens": 2048},
    "4": {"name": "Technical Interviewer", "system_instruction": "Generate five technical questions with answers and examples.", "temperature": 0.7, "max_output_tokens": 4096}
}
while True:
    # Display available modes dynamically.
    for key, mode in AI_MODES.items():
        print(key, mode["name"])
    print("5 Exit")
    choice = input("Choose mode: ").strip()
    if choice == "5":
        break
    if choice not in AI_MODES:
        print("Invalid selection")
        continue
    prompt = input("Prompt: ").strip()
    if not prompt:
        continue
    mode = AI_MODES[choice]
    # Apply the selected mode without duplicating API logic.
    config = types.GenerateContentConfig(
        system_instruction=mode["system_instruction"],
        temperature=mode["temperature"],
        max_output_tokens=mode["max_output_tokens"]
    )
    response = client.models.generate_content(model=MODEL, contents=prompt, config=config)
    print(response.text or "No visible text")
    if response.usage_metadata:
        print("Total tokens:", response.usage_metadata.total_token_count)
```

Run: `python 01_basics/08_multi_mode_assistant.py`

## Finish reasons and debugging

| Reason | Interpretation |
|---|---|
| STOP | Normal stopping condition |
| MAX_TOKENS | Generation budget reached |
| SAFETY | Safety-related termination |
| RECITATION | Recitation-related termination |

Inspect the actual response; reasons vary by model and request. A normal stop does not guarantee correctness.

## Revision cheat sheet

- Start with model defaults; change one setting at a time.
- Temperature controls sampling, not intelligence or truthfulness.
- Output limits help control verbosity and costs, but can truncate JSON.
- Top-k, candidate count and other settings are model-dependent; consult documentation.
- `input(...) or "1.0"` selects a default for an empty string; `float()` converts it to a number.
- Local range checks do not replace API-side validation.

<details><summary>Does temperature zero guarantee identical responses?</summary>
No. Backend implementation and other factors can still produce variation.
</details>

<details><summary>Why might a 100-token budget return little visible text?</summary>
Thinking or other generation overhead may consume the budget, depending on the model.
</details>

## Practical assignment

Build the multi-mode assistant above. Compare the same prompt across modes, repeat each test three times, and record settings, finish reason, output length and token usage. Keep other variables fixed when testing temperature alone. The mode settings are illustrative, not optimized production defaults. Add stop sequences only after checking model support.

## Learning checklist

- [ ] Understand temperature, top-p and top-k
- [ ] Experiment with output budgets
- [ ] Inspect finish reasons
- [ ] Build AI playground
- [ ] Build multi-mode assistant

## References and next steps

- [Google Gen AI SDK](https://googleapis.github.io/python-genai/)
- [Gemini text generation](https://ai.google.dev/gemini-api/docs/text-generation)
- [Python tutorial](https://docs.python.org/3/tutorial/)
- [Next lesson](LESSON-04.md)

> **Verification:** Examples are reconstructed revision notes from our learning journey, not verbatim transcripts. Python syntax checked; live API behavior and model-specific configuration support are not tested.
