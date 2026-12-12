# 🧠 Lesson 04 — Tokens, Context Window & API Cost Optimization

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-API-4285F4) ![Phase](https://img.shields.io/badge/Phase_02-LLM_Fundamentals-blue) ![Level](https://img.shields.io/badge/Level-Beginner-green)

> **AI Agent Development Journey** · Python + Google Gen AI SDK
>
> **Goal:** Measure, manage and optimize LLM token consumption before building autonomous agents.

## 📊 Learning dashboard

| Lesson | Topic | Status |
|---|---|---|
| 01 | API requests and responses | ✅ Covered |
| 02 | System instructions and prompt engineering | ✅ Covered |
| 03 | Generation configuration | ✅ Covered |
| 04 | Tokens, context and cost optimization | 📖 Current |
| 05 | Structured JSON output and Pydantic | ⏳ Upcoming |

## 📚 Table of contents

- [Token fundamentals](#token-fundamentals)
- [Token counting](#token-counting)
- [Context window](#context-window)
- [Model information](#model-information)
- [API cost calculation](#api-cost-calculation)
- [Practical project](#practical-project)
- [Optimization strategies](#optimization-strategies)
- [Practical assignment](#practical-assignment)
- [Learning checklist](#learning-checklist)

## Token fundamentals

A token is a unit of text processed by an LLM. It can represent a word, part of a word, punctuation or whitespace. A tokenizer converts text into numerical token IDs.

```mermaid
flowchart LR
    A[Input text] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[LLM]
    D --> E[Generated tokens]
    E --> F[Output text]
```

For typical English prose, 100 words may consume roughly 133 tokens. Code, JSON and other languages can differ substantially.

| Category | SDK metadata field | Meaning |
|---|---|---|
| Input | `prompt_token_count` | Prompt, instructions and supplied context |
| Output | `candidates_token_count` | Generated candidate content |
| Thinking | `thoughts_token_count` | Internal reasoning tokens, when reported |
| Cached | `cached_content_token_count` | Cached subset of input tokens |
| Tool use | `tool_use_prompt_token_count` | Additional tool-use prompt tokens, when reported |
| Total | `total_token_count` | Reported total consumption |

> [!IMPORTANT]
> Cached tokens are generally already included in input tokens. Do not add them again. Thinking tokens may contribute to billable output.

## Token counting

### Setup

```bash
pip install google-genai python-dotenv
```

Create `.env` with `GEMINI_API_KEY=your_api_key_here`. Keep `.env`, `.venv/` and `__pycache__/` in `.gitignore`.

### `01_basics/09_tokenization.py`

```python
import os
from dotenv import load_dotenv
from google import genai

# 1. Load credentials and initialize the SDK.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

# 2. Accept the user's prompt.
prompt = input("Enter your prompt: ").strip()

# 3. Count input tokens before generating content.
count = client.models.count_tokens(model=MODEL, contents=prompt)
print("Characters:", len(prompt))
print("Words:", len(prompt.split()))
print("Estimated tokens:", count.total_tokens)

# 4. Generate content and inspect actual usage.
response = client.models.generate_content(model=MODEL, contents=prompt)
print(response.text)
usage = response.usage_metadata
if usage:
    print("Input:", usage.prompt_token_count)
    print("Output:", usage.candidates_token_count)
    print("Thinking:", usage.thoughts_token_count or 0)
    print("Cached:", usage.cached_content_token_count or 0)
    print("Total:", usage.total_token_count)
```

`count_tokens()` estimates input consumption without generating an answer. `generate_content()` generates content and reports actual usage. Count the complete request context when possible; counting only the user prompt omits instructions and other inputs.

## Context window

The context window is the model's working capacity for processing information. It can include system instructions, user messages, history, documents and tool results. Gemini exposes separate input and output limits; respect both.

```mermaid
flowchart TD
    A[System instructions] --> F[Model context]
    B[Conversation history] --> F
    C[User prompt] --> F
    D[Documents] --> F
    E[Tool results] --> F
    F --> G[Generated response]
```

### Why history increases consumption

Assume each turn has 100 new input tokens and 200 output tokens, with full history resent and no caching or thinking.

| Call | Previous history | New input | Output | Total |
|---|---:|---:|---:|---:|
| 1 | 0 | 100 | 200 | 300 |
| 2 | 300 | 100 | 200 | 600 |
| 3 | 600 | 100 | 200 | 900 |
| 4 | 900 | 100 | 200 | 1,200 |
| **Total** | **1,800** | **400** | **800** | **3,000** |

With fixed input `I`, output `O` and `n` turns, cumulative consumption in this simplified scenario is `(I + O) * n * (n + 1) / 2`.

## Model information

### `01_basics/10_model_information.py`

```python
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Retrieve model-specific limits instead of hardcoding them.
model = client.models.get(model="gemini-3.5-flash-lite")
print("Name:", model.name)
print("Input limit:", model.input_token_limit)
print("Output limit:", model.output_token_limit)
print(model.model_dump_json(indent=2))
```

## API cost calculation

```text
Input cost  = input tokens / 1,000,000 × input rate
Output cost = (candidate tokens + thinking tokens) / 1,000,000 × output rate
Total cost  = input cost + output cost
```

| Example parameter | Value |
|---|---:|
| Input rate per million | $0.25 |
| Output rate per million | $1.50 |
| Input tokens | 2,000 |
| Billable output tokens | 1,000 |
| Input cost | $0.0005 |
| Output cost | $0.0015 |
| Total per request | $0.0020 |
| 1,000 requests | $2.00 |

> [!WARNING]
> These are hypothetical rates, not verified model prices. See [official Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing). Actual billing can include caching discounts, tools, storage, taxes and free-tier allowances.

## Practical project

### AI Token & Cost Tracker — `01_basics/11_token_cost_tracker.py`

```mermaid
flowchart TD
    A[User prompt] --> B[Count estimated input tokens]
    B --> C{Within budget?}
    C -- No --> A
    C -- Yes --> D[Generate response]
    D --> E[Read usage metadata]
    E --> F[Calculate estimated cost]
    F --> G[Update session totals]
    G --> A
```

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# STEP 1: Initialize Gemini.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
SYSTEM_INSTRUCTION = "You are a helpful technical assistant. Be concise."

# STEP 2: Define application budgets and illustrative prices.
MAX_INPUT_TOKENS = 5000
MAX_OUTPUT_TOKENS = 2048
INPUT_PRICE = 0.25
OUTPUT_PRICE = 1.50
USD_TO_INR = 90.0  # Assumed exchange rate, not live.

# STEP 3: Initialize session counters.
total_requests = 0
total_input = total_output = total_thinking = total_tokens = 0
total_cost = 0.0

# STEP 4: Separate cost calculation from the application loop.
def calculate_cost(input_tokens, output_tokens, thinking_tokens=0):
    input_cost = input_tokens / 1_000_000 * INPUT_PRICE
    output_cost = (output_tokens + thinking_tokens) / 1_000_000 * OUTPUT_PRICE
    return input_cost + output_cost

print("=== AI Token & Cost Tracker ===")
print("Type 'exit' to close. Costs use illustrative pricing.")

# STEP 5: Continuously accept prompts.
while True:
    prompt = input("\nEnter your prompt: ").strip()
    if prompt.lower() == "exit":
        break
    if not prompt:
        continue

    # STEP 6: Estimate input including system instructions.
    # Concatenation is an approximation of the actual request.
    count = client.models.count_tokens(
        model=MODEL, contents=SYSTEM_INSTRUCTION + "\n" + prompt
    )
    estimated_tokens = count.total_tokens
    print("Estimated input tokens:", estimated_tokens)

    # STEP 7: Reject oversized inputs before generation.
    if estimated_tokens > MAX_INPUT_TOKENS:
        print("Input exceeds application token budget.")
        continue

    # STEP 8: Configure and invoke the model.
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            max_output_tokens=MAX_OUTPUT_TOKENS
        )
    )
    print("\nAI:", response.text)
    total_requests += 1

    # STEP 9: Extract actual token usage.
    usage = response.usage_metadata
    if not usage:
        print("Usage unavailable; session cost may be incomplete.")
        continue
    inputs = usage.prompt_token_count or 0
    outputs = usage.candidates_token_count or 0
    thinking = usage.thoughts_token_count or 0
    cached = usage.cached_content_token_count or 0
    consumed = usage.total_token_count or 0

    # STEP 10: Calculate estimated request cost.
    cost = calculate_cost(inputs, outputs, thinking)

    # STEP 11: Accumulate session statistics.
    total_input += inputs
    total_output += outputs
    total_thinking += thinking
    total_tokens += consumed
    total_cost += cost

    # STEP 12: Display request and session statistics.
    print("Input:", inputs, "Output:", outputs)
    print("Thinking:", thinking, "Cached:", cached)
    print("Request tokens:", consumed)
    print(f"Request cost: ${cost:.6f}")
    print(f"Session cost: ${total_cost:.6f}")
    print(f"Session cost (INR): Rs. {total_cost * USD_TO_INR:.4f}")

# STEP 13: Display final session report.
print("\n=== Final Session Summary ===")
print("Generation requests:", total_requests)
print("Input tokens:", total_input)
print("Output tokens:", total_output)
print("Thinking tokens:", total_thinking)
print("Total tokens:", total_tokens)
print(f"Estimated total cost: ${total_cost:.6f}")
```

Run from the repository root:

```bash
python 01_basics/11_token_cost_tracker.py
```

### Example output (simulated)

```text
Enter your prompt: Explain REST API.
Estimated input tokens: 35
AI: REST is an architectural style for networked applications.
Input: 35 Output: 40
Thinking: 50 Cached: 0
Request tokens: 125
Request cost: $0.000144
Session cost: $0.000144
Session cost (INR): Rs. 0.0129
```

### Python concepts used

| Concept | Purpose |
|---|---|
| `def` / `return` | Reusable cost calculation |
| `+=` | Accumulate session usage |
| `or 0` | Handle missing optional counts |
| `:.6f` | Display small decimal costs |
| `while True` | Continuous interaction |

## Optimization strategies

| Strategy | Benefit |
|---|---|
| Concise instructions | Reduce repeated input |
| Output limits | Control generation consumption |
| History summarization | Reduce growing context |
| Context caching | Reduce eligible repeated input costs |
| RAG | Retrieve relevant document sections only |
| Model routing | Use economical models for simpler tasks |
| Agent iteration limits | Prevent uncontrolled calls |
| Deterministic Python tools | Avoid unnecessary LLM requests |

### Future capstone: CMS Content Validation Agent

Use Python for deterministic HTML checks (links, bold, superscripts and subscripts). Use the LLM for semantic comparisons and translation quality. A hypothetical five-call validation consuming 22,000 tokens per page would consume 2.2 million tokens for 100 pages.

## Practical assignment

Build `01_basics/12_budget_controlled_assistant.py`.

- [ ] Accept prompts continuously and reject empty inputs.
- [ ] Count estimated input tokens before generation.
- [ ] Reject inputs above 5,000 tokens.
- [ ] Set maximum output tokens to 2,048.
- [ ] Calculate input and output costs separately.
- [ ] Track cumulative session tokens and costs.
- [ ] Set an estimated session budget of $0.05.
- [ ] Reject requests whose estimated maximum cost exceeds the remaining budget.
- [ ] Print a final session report on `exit`.

<details>
<summary>💡 Hint — budget validation</summary>

```python
SESSION_BUDGET = 0.05
remaining_budget = SESSION_BUDGET - total_cost
estimated_max_cost = calculate_cost(estimated_tokens, MAX_OUTPUT_TOKENS)
if estimated_max_cost > remaining_budget:
    print("Insufficient estimated session budget.")
    continue  # Inside the application loop.
```

This is an estimated guardrail, not a guaranteed billing cap. Account for model-specific thinking budgets, actual request overhead and other charges in production.

</details>

## Learning checklist

- [ ] Understand tokenization and token categories.
- [ ] Implement `count_tokens()`.
- [ ] Retrieve model token limits.
- [ ] Understand context and conversation history growth.
- [ ] Calculate estimated API costs.
- [ ] Implement the token tracker.
- [ ] Complete the budget-controlled assistant.

## Limitations and references

The examples retain the model identifier from the learning project and have not been tested against a live API account. Model availability and SDK support may vary. The tracker uses hypothetical pricing, approximates request input, stores statistics only in memory and does not handle API exceptions, missing usage comprehensively, caching discounts or tool charges.

- [Gemini token documentation](https://ai.google.dev/gemini-api/docs/tokens)
- [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)
- [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/)

---

**Key takeaway:** An effective AI agent must manage context, token consumption and cost — not just generate responses.

**Next:** Lesson 05 — Structured JSON Output, JSON Schema & Pydantic.
