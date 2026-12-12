# 🧠 Lesson 01 — API Fundamentals & Response Processing

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-API-4285F4) ![Phase](https://img.shields.io/badge/Phase_02-LLM_Fundamentals-blue) ![Level](https://img.shields.io/badge/Level-Beginner-green)

> **AI Agent Development Journey** · Python + Google Gen AI SDK
>
> **Goal:** Understand how Python communicates with an LLM and processes the response.

## 📊 Learning dashboard

| Lesson | Topic | Status |
|---|---|---|
| 01 | [API fundamentals and response processing](LESSON-01.md) | 📖 Revision |
| 02 | [System instructions and prompt engineering](LESSON-02.md) | ✅ Covered |
| 03 | [Generation configuration](LESSON-03.md) | ✅ Covered |
| 04 | [Tokens and API costs](LESSON-04.md) | ✅ Covered |
| 05 | [Structured JSON and Pydantic](LESSON-05.md) | ✅ Covered |
| 06 | [Streaming responses](LESSON-06.md) | ✅ Covered |
| 07 | [Exception handling and retries](LESSON-07.md) | ⏳ Upcoming |

**Course coverage:** 6 of 7 fundamentals lessons presented. Exercise completion is tracked separately.

## 📚 Table of contents

- [Setup](#setup)
- [Learning objectives](#learning-objectives)
- [API fundamentals](#api-fundamentals)
- [Practical implementations](#practical-implementations)
- [Response anatomy](#response-anatomy)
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

Understand the request-response lifecycle, SDK client, model selection, response text, candidates, finish reasons and usage metadata.

## API fundamentals

An LLM predicts tokens conditioned on input. An API exposes model capabilities to software; the SDK wraps HTTP requests in Python methods. A model is not an agent: it does not independently execute business operations merely because it produces text.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Python application
    participant G as Gemini API
    U->>P: Prompt
    P->>G: Model and contents
    G-->>P: Response and metadata
    P-->>U: Display text
```

| Concept | Meaning |
|---|---|
| API key | Credential authenticating requests |
| Client | SDK object managing API calls |
| Model | Selected generation model |
| Contents | Input text or messages |
| Response | Generated candidates and metadata |
| Token | Unit of model input or output |

## Practical implementations

### `01_first_api_call.py`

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

# Send a single prompt and wait for the full response.
response = client.models.generate_content(
    model=MODEL,
    contents="Explain AI agents in simple terms."
)
# The convenience property extracts visible text.
print(response.text or "No visible text returned.")
```

Run: `python 01_basics/01_first_api_call.py`

### `02_understanding_response.py`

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

# Repeat until the user exits. Each request is independent.
while True:
    prompt = input("Ask AI: ").strip()
    if prompt.lower() == "exit":
        break
    if not prompt:
        continue

    response = client.models.generate_content(model=MODEL, contents=prompt)
    print("\nAI:", response.text or "No visible text")

    # Inspect the entire SDK response as JSON for learning.
    print(response.model_dump_json(indent=2))
    print("Model version:", response.model_version)

    # Candidates may be absent, for example when a request is blocked.
    for candidate in response.candidates or []:
        print("Finish reason:", candidate.finish_reason)
        if candidate.content:
            print("Role:", candidate.content.role)
            for part in candidate.content.parts or []:
                print("Part contains text:", part.text is not None)

    # Metadata may be unavailable; do not assume it always exists.
    usage = response.usage_metadata
    if usage is not None:
        print("Input tokens:", usage.prompt_token_count)
        print("Output tokens:", usage.candidates_token_count)
        print("Total tokens:", usage.total_token_count)
```

Run: `python 01_basics/02_understanding_response.py`

## Response anatomy

```mermaid
flowchart TD
    R[GenerateContentResponse] --> C[Candidates]
    C --> T[Content: role and parts]
    C --> F[Finish reason]
    R --> U[Usage metadata]
    R --> V[Model version]
    T --> X[Visible text convenience property]
```

| Field | Purpose |
|---|---|
| `response.text` | Convenience access to generated visible text |
| `candidates` | Alternative generated results, if present |
| `content.parts` | Text or other content parts |
| `finish_reason` | Why generation stopped |
| `prompt_token_count` | Input usage |
| `candidates_token_count` | Candidate output usage |
| `total_token_count` | Total reported usage, potentially including thinking |

Example (illustrative): input 20, output 80, thinking 10, total 110 tokens. `STOP` typically means normal completion; `MAX_TOKENS` means the output budget was reached. Other reasons can indicate safety or other termination conditions.

## Revision cheat sheet

- `generate_content()` is a buffered request; streaming comes in Lesson 6.
- `model_dump_json(indent=2)` exposes the response structure for debugging; avoid logging sensitive prompts or outputs in production.
- A `while` loop does not create conversation memory. Earlier turns must be supplied explicitly or managed by a chat abstraction.
- API failures are not handled comprehensively yet; Lesson 7 covers this.

<details><summary>Why can response.text be empty?</summary>
The response may be blocked, contain non-text parts, or have no visible output. Inspect candidates and metadata before assuming success.
</details>

<details><summary>Is the SDK itself an AI agent?</summary>
No. It provides model access. Agent orchestration adds tools, state and controlled execution.
</details>

## Practical assignment

Build `02_understanding_response.py` with dynamic prompts, an exit condition, full response inspection, model version, finish reason and token statistics. Test an empty prompt and two unrelated questions. Explain why the second question does not automatically know the first.

## Learning checklist

- [ ] Configure environment and API key
- [ ] Make first API call
- [ ] Inspect response JSON
- [ ] Read candidate and usage metadata
- [ ] Implement continuous input loop

## References and next steps

- [Google Gen AI SDK](https://googleapis.github.io/python-genai/)
- [Gemini text generation](https://ai.google.dev/gemini-api/docs/text-generation)
- [Python tutorial](https://docs.python.org/3/tutorial/)
- [Next lesson](LESSON-02.md)

> **Verification:** Examples are reconstructed revision notes from our learning journey, not verbatim transcripts. Python syntax checked; live API behavior and model-specific configuration support are not tested.
