# ⚡ Lesson 06 — Streaming Responses using Python & Gemini

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-API-4285F4) ![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063) ![Phase](https://img.shields.io/badge/Phase_02-LLM_Fundamentals-blue) ![Level](https://img.shields.io/badge/Level-Beginner-green)

> **AI Agent Development Journey** · Python + Google Gen AI SDK
>
> **Goal:** Deliver progressive AI responses, reconstruct complete output, measure performance and build a real-time technical assistant.

## 📊 Learning dashboard

| Lesson | Topic | Status |
|---|---|---|
| 01 | API fundamentals | ✅ Covered |
| 02 | System instructions and prompt engineering | ✅ Covered |
| 03 | Generation configuration | ✅ Covered |
| 04 | [Tokens, context and cost optimization](LESSON-04.md) | ✅ Covered |
| 05 | [Structured JSON and Pydantic](LESSON-05.md) | ✅ Covered |
| 06 | Streaming responses | 📖 Current |
| 07 | Exception handling, rate limits and retries | ⏳ Upcoming |

**Progress:** 5 of 7 previous fundamentals lessons covered (71%); Lesson 6 in progress. Coverage does not imply exercises have been completed.

## 📚 Table of contents

- [Learning objectives](#learning-objectives)
- [Streaming fundamentals](#streaming-fundamentals)
- [Setup](#setup)
- [Practical 1 — Basic streaming](#practical-1--basic-streaming)
- [Practical 2 — Python generators](#practical-2--python-generators)
- [Practical 3 — Response accumulation](#practical-3--response-accumulation)
- [Practical 4 — Performance monitoring](#practical-4--performance-monitoring)
- [Generation configuration](#generation-configuration)
- [Practical 5 — Structured JSON streaming](#practical-5--structured-json-streaming)
- [Practical project](#practical-project)
- [Performance experiment](#performance-experiment)
- [Production architecture](#production-architecture)
- [Revision cheat sheet](#revision-cheat-sheet)
- [Practical assignment](#practical-assignment)
- [Repository structure](#repository-structure)
- [Learning checklist](#learning-checklist)
- [References and next steps](#references-and-next-steps)

## Learning objectives

- Understand buffered versus streamed responses and response chunks.
- Use Python iterators, generators and `yield`.
- Display and accumulate streamed text.
- Measure first-visible-text latency, total time and effective throughput.
- Track token usage without double-counting metadata.
- Reconstruct and validate streamed JSON with Pydantic.
- Build a real-time assistant with cost tracking and Markdown export.

## Streaming fundamentals

Non-streaming generation waits for the entire response. Streaming delivers response objects incrementally through one API request. It improves perceived latency, not necessarily total generation speed.

| Feature | Non-streaming | Streaming |
|---|---|---|
| SDK method | `generate_content()` | `generate_content_stream()` |
| Delivery | Complete response | Incremental chunks |
| First visible text | After response completes | As text arrives |
| JSON validation | Direct | Accumulate first |
| Token pricing | Standard | Generally same applicable rates |
| Best use | Background tasks, simple integrations | Interactive assistants |

```mermaid
sequenceDiagram
    participant U as User
    participant P as Python application
    participant G as Gemini API
    U->>P: Enter prompt
    P->>G: One streaming request
    loop Incoming chunks
        G-->>P: Text or metadata
        P-->>U: Display available text
    end
    G-->>P: Stream ends
    P->>P: Join text and process usage
    P-->>U: Final statistics
```

### Response chunks

| Chunk | Example text |
|---|---|
| 1 | `Sitecore is` |
| 2 | ` a digital experience` |
| 3 | ` platform.` |

Combined: `Sitecore is a digital experience platform.`

> [!IMPORTANT]
> A chunk is not necessarily a token or word. Some chunks contain metadata or no visible text. Preserve whitespace and never strip individual chunks.

## Setup

Use the existing virtual environment and `.env` with `GEMINI_API_KEY`. Never commit the key.

```bash
pip install google-genai python-dotenv "pydantic>=2,<3"
```

All examples retain the model identifier used in earlier lessons: `gemini-3.5-flash-lite`. Model availability and structured streaming support depend on the account and SDK version.

## Practical 1 — Basic streaming

**File:** `01_basics/18_basic_streaming.py`

```python
import os
from dotenv import load_dotenv
from google import genai

# STEP 1: Load environment variables and initialize the client.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

# STEP 2: Read the user prompt.
prompt = input("Enter your prompt: ").strip()

# STEP 3: Request an iterable sequence of response chunks.
response_stream = client.models.generate_content_stream(
    model=MODEL, contents=prompt
)

# STEP 4: Display each available text chunk immediately.
print("\n--- AI Response ---\n")
for chunk in response_stream:
    if chunk.text:
        # end prevents extra newlines; flush writes immediately.
        print(chunk.text, end="", flush=True)

# STEP 5: Move to a new line after the stream ends.
print("\n\n--- Stream Ended ---")
```

Run: `python 01_basics/18_basic_streaming.py`

Test: Explain Sitecore Helix architecture with practical examples.

## Practical 2 — Python generators

A normal function returns a result once; a generator pauses at `yield` and resumes when the next value is requested. This resembles C# `yield return` and `IEnumerable<T>`.

```python
def get_numbers():
    for number in range(1, 6):
        yield number

for number in get_numbers():
    print(number)
```

**File:** `01_basics/19_generator_basics.py` (offline simulation; no API tokens).

```python
import time

# STEP 1: Define a generator that simulates incoming text.
def generate_text():
    chunks = ["Welcome ", "to ", "AI ", "Agent ", "Development."]
    for chunk in chunks:
        # Simulate generation or network latency.
        time.sleep(0.5)
        # Yield one value and pause until the next iteration.
        yield chunk

# STEP 2: Create the generator without consuming it yet.
response_stream = generate_text()

# STEP 3: Consume the values incrementally.
print("Simulated AI Response:\n")
for chunk in response_stream:
    print(chunk, end="", flush=True)

# STEP 4: Finish the output.
print("\n\nStreaming completed.")
```

## Practical 3 — Response accumulation

Collect text in a list and join once at the end. This allows saving, conversation history and JSON validation while still displaying output progressively.

```mermaid
flowchart LR
    A[Incoming chunk] --> B{Has text?}
    B -->|Yes| C[Print immediately]
    C --> D[Append to list]
    B -->|No| E[Continue]
    D --> E
    E --> F{Stream ended?}
    F -->|No| A
    F -->|Yes| G[Join all text]
```

**File:** `01_basics/20_stream_accumulator.py`

```python
import os
from dotenv import load_dotenv
from google import genai

# STEP 1: Initialize the client.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
prompt = input("Enter your prompt: ").strip()

# STEP 2: Prepare storage and a chunk counter.
response_chunks = []
chunk_count = 0

# STEP 3: Start streaming.
response_stream = client.models.generate_content_stream(
    model=MODEL, contents=prompt
)
print("\n--- AI Response ---\n")

# STEP 4: Display and retain text, counting all response objects.
for chunk in response_stream:
    chunk_count += 1
    if chunk.text:
        print(chunk.text, end="", flush=True)
        response_chunks.append(chunk.text)

# STEP 5: Reconstruct the response without extra separators.
full_response = "".join(response_chunks)

# STEP 6: Display statistics and export the response.
print("\n\n--- Streaming Statistics ---")
print("Total Chunks:", chunk_count)
print("Characters:", len(full_response))
print("Words:", len(full_response.split()))
with open("ai_response.txt", "w", encoding="utf-8") as file:
    file.write(full_response)
print("Response saved to ai_response.txt")
```

> The output file is overwritten on each run. A stream ending does not guarantee the response is complete in meaning; inspect finish reasons in robust applications.

## Practical 4 — Performance monitoring

| Metric | Definition |
|---|---|
| TTFT | Time to first generated token |
| First-text latency | Time from request start to first visible text chunk; practical approximation of user-visible TTFT |
| Total response time | Elapsed time until stream ends |
| Effective throughput | Candidate output tokens / total elapsed seconds |
| Chunk count | Number of response objects, not tokens |

```mermaid
gantt
    title Illustrative latency comparison (seconds)
    dateFormat X
    axisFormat %S
    section Buffered
    Wait for full response :a, 0, 6
    section Streaming
    Wait for first text :b, 0, 1
    Progressive delivery :c, 1, 6
```

**File:** `01_basics/21_stream_performance.py`

```python
import os
import time
from dotenv import load_dotenv
from google import genai

# STEP 1: Initialize client and read prompt.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
prompt = input("Enter your prompt: ").strip()

# STEP 2: Initialize high-resolution timing and storage.
first_text_time = None
chunk_count = 0
response_chunks = []
usage = None
start_time = time.perf_counter()

# STEP 3: Start the stream.
response_stream = client.models.generate_content_stream(
    model=MODEL, contents=prompt
)
print("\n--- AI Response ---\n")

# STEP 4: Measure first text and retain latest usage metadata.
for chunk in response_stream:
    chunk_count += 1
    if chunk.text:
        if first_text_time is None:
            first_text_time = time.perf_counter()
        print(chunk.text, end="", flush=True)
        response_chunks.append(chunk.text)
    if chunk.usage_metadata is not None:
        usage = chunk.usage_metadata

# STEP 5: Calculate elapsed time and reconstruct output.
total_time = time.perf_counter() - start_time
full_response = "".join(response_chunks)
print("\n\n--- Performance Statistics ---")
if first_text_time is not None:
    print(f"Time to First Text: {first_text_time - start_time:.3f}s")
else:
    print("No visible text received.")
print(f"Total Response Time: {total_time:.3f}s")
print("Total Chunks:", chunk_count)
print("Characters:", len(full_response))

# STEP 6: Report token usage once, after the stream.
if usage is not None:
    output_tokens = usage.candidates_token_count or 0
    print("Input Tokens:", usage.prompt_token_count)
    print("Output Tokens:", output_tokens)
    print("Thinking Tokens:", usage.thoughts_token_count or 0)
    print("Total Tokens:", usage.total_token_count)
    if total_time > 0:
        print(f"Effective Throughput: {output_tokens / total_time:.2f} tokens/sec")
else:
    print("Usage metadata unavailable.")
```

### 📈 Example performance dashboard

| First visible text | Total time | Chunks | Effective throughput |
|---:|---:|---:|---:|
| 0.84 s | 4.32 s | 24 | 74.07 tokens/s |

| Token category | Count |
|---|---:|
| Input | 45 |
| Output | 320 |
| Thinking | 100 |
| Total | 465 |

Illustrative values, not measured benchmarks. Effective throughput includes network latency and terminal overhead.

> [!WARNING]
> Do not sum usage metadata from every chunk: values may be cumulative. Retain the latest available metadata. Interrupted streams may lack final usage and still incur charges.

## Generation configuration

Streaming supports generation configuration just like buffered generation, subject to model support.

```python
from google.genai import types

config = types.GenerateContentConfig(
    system_instruction="You are a senior software development instructor.",
    temperature=1.0,
    max_output_tokens=2048
)
# Assumes client, MODEL and prompt are already defined.
for chunk in client.models.generate_content_stream(
    model=MODEL, contents=prompt, config=config
):
    if chunk.text:
        print(chunk.text, end="", flush=True)
```

## Practical 5 — Structured JSON streaming

Individual chunks may contain incomplete JSON, such as `{"topic":` followed by `"Python"}`. Do not call `json.loads()` on every chunk. Accumulate the entire response and validate it before executing business logic.

```mermaid
flowchart TD
    A[Prompt and Pydantic schema] --> B[Gemini streaming request]
    B --> C[Receive and append JSON chunks]
    C --> D{Stream ended?}
    D -->|No| C
    D -->|Yes| E[Join text]
    E --> F{Pydantic validation}
    F -->|Valid| G[Process Python object]
    F -->|Invalid| H[Handle validation error]
```

**File:** `01_basics/22_structured_streaming.py`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

# STEP 1: Initialize Gemini.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

# STEP 2: Define the expected response contract.
class TechnicalTopic(BaseModel):
    topic: str
    definition: str
    advantages: list[str]
    disadvantages: list[str]
    practical_example: str

# STEP 3: Read the topic and configure structured output.
topic = input("Enter technical topic: ").strip()
config = types.GenerateContentConfig(
    system_instruction="You are a senior software development instructor.",
    response_mime_type="application/json",
    response_schema=TechnicalTopic,
    max_output_tokens=4096
)

# STEP 4: Request a streamed JSON response.
response_stream = client.models.generate_content_stream(
    model=MODEL, contents=f"Explain the technical topic: {topic}", config=config
)

# STEP 5: Display and accumulate partial JSON strings.
response_chunks = []
print("\n--- Streaming JSON ---\n")
for chunk in response_stream:
    if chunk.text:
        print(chunk.text, end="", flush=True)
        response_chunks.append(chunk.text)

# STEP 6: Validate only the reconstructed response.
full_response = "".join(response_chunks)
try:
    result = TechnicalTopic.model_validate_json(full_response)
    # STEP 7: Access the validated Python object.
    print("\n\n--- Validated Technical Report ---")
    print("Topic:", result.topic)
    print("Definition:", result.definition)
    print("\nAdvantages:")
    for advantage in result.advantages:
        print("-", advantage)
    print("\nDisadvantages:")
    for disadvantage in result.disadvantages:
        print("-", disadvantage)
    print("\nPractical Example:", result.practical_example)
except ValidationError as error:
    print("\nStructured response validation failed.")
    print(error)
```

Schema validation does not establish factual accuracy. Structured streaming support is model-dependent.

## Practical project

### 🚀 Real-Time AI Technical Assistant

Combine Lessons 1–6: dynamic prompts, streaming and buffered modes, configuration, latency, token tracking, estimated cost, Markdown export and session statistics.

```mermaid
flowchart TD
    A[Console menu and prompt] --> B[Generation configuration]
    B --> C{Response mode}
    C -->|Streaming| D[Receive and display chunks]
    C -->|Buffered| E[Receive complete response]
    D --> F[Standardized result]
    E --> F
    F --> G[Performance and cost tracker]
    G --> H[Session dashboard]
    G --> I[Optional Markdown export]
```

**File:** `01_basics/23_realtime_ai_assistant.py`

```python
import os
import time
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types

# STEP 1: Initialize the API client.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

# STEP 2: Define shared application configuration.
SYSTEM_INSTRUCTION = """You are a senior software development instructor.
Explain technical concepts clearly, with practical examples.
Use well-structured Markdown and avoid unnecessary explanations."""
MAX_OUTPUT_TOKENS = 2048
# Illustrative USD rates per million tokens, NOT verified model prices.
INPUT_PRICE = 0.25
OUTPUT_PRICE = 1.50

# STEP 3: Store session-level statistics in memory.
session = {
    "requests": 0, "streaming_requests": 0, "normal_requests": 0,
    "total_tokens": 0, "total_cost": 0.0, "total_time": 0.0,
    "missing_usage": 0
}

# STEP 4: Reuse the same configuration for both modes.
def get_config():
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=1.0, max_output_tokens=MAX_OUTPUT_TOKENS
    )

# STEP 5: Stream, display and accumulate response text.
def generate_streaming(prompt):
    start_time = time.perf_counter()
    first_text_time = None
    response_chunks = []
    chunk_count = 0
    usage = None
    response_stream = client.models.generate_content_stream(
        model=MODEL, contents=prompt, config=get_config()
    )
    print("\n--- Streaming AI Response ---\n")
    for chunk in response_stream:
        chunk_count += 1
        if chunk.text:
            # Record only the first visible text timestamp.
            if first_text_time is None:
                first_text_time = time.perf_counter()
            print(chunk.text, end="", flush=True)
            response_chunks.append(chunk.text)
        # Keep the latest metadata, not the sum of all chunks.
        if chunk.usage_metadata is not None:
            usage = chunk.usage_metadata
    end_time = time.perf_counter()
    print()
    # Both generation functions return the same dictionary shape.
    return {
        "text": "".join(response_chunks), "usage": usage,
        "chunks": chunk_count,
        "first_text_time": (first_text_time - start_time
                            if first_text_time is not None else None),
        "total_time": end_time - start_time, "mode": "streaming"
    }

# STEP 6: Implement buffered generation for comparison.
def generate_normal(prompt):
    start_time = time.perf_counter()
    response = client.models.generate_content(
        model=MODEL, contents=prompt, config=get_config()
    )
    end_time = time.perf_counter()
    full_response = response.text or ""
    print("\n--- AI Response ---\n")
    print(full_response)
    return {
        "text": full_response, "usage": response.usage_metadata,
        "chunks": None, "first_text_time": None,
        "total_time": end_time - start_time, "mode": "normal"
    }

# STEP 7: Estimate cost using input and billable output tokens.
def calculate_cost(usage):
    if usage is None:
        return None
    input_tokens = usage.prompt_token_count or 0
    output_tokens = usage.candidates_token_count or 0
    thinking_tokens = usage.thoughts_token_count or 0
    input_cost = input_tokens / 1_000_000 * INPUT_PRICE
    output_cost = (output_tokens + thinking_tokens) / 1_000_000 * OUTPUT_PRICE
    return input_cost + output_cost

# STEP 8: Display request-level statistics.
def display_statistics(result):
    print("\n--- Request Statistics ---")
    print("Response Mode:", result["mode"])
    print(f"Total Response Time: {result['total_time']:.3f}s")
    if result["first_text_time"] is not None:
        print(f"Time to First Text: {result['first_text_time']:.3f}s")
    if result["chunks"] is not None:
        print("Chunks Received:", result["chunks"])
    print("Response Characters:", len(result["text"]))
    usage = result["usage"]
    if usage is not None:
        print("\n--- Token Usage ---")
        print("Input Tokens:", usage.prompt_token_count or 0)
        print("Output Tokens:", usage.candidates_token_count or 0)
        print("Thinking Tokens:", usage.thoughts_token_count or 0)
        print("Total Tokens:", usage.total_token_count or 0)
    cost = calculate_cost(usage)
    print(f"Estimated API Cost: ${cost:.6f}" if cost is not None
          else "Estimated API Cost: Unavailable")

# STEP 9: Update cumulative statistics once per finished request.
def update_session(result):
    session["requests"] += 1
    session["total_time"] += result["total_time"]
    key = "streaming_requests" if result["mode"] == "streaming" else "normal_requests"
    session[key] += 1
    usage = result["usage"]
    if usage is not None:
        session["total_tokens"] += usage.total_token_count or 0
        cost = calculate_cost(usage)
        if cost is not None:
            session["total_cost"] += cost
    else:
        session["missing_usage"] += 1

# STEP 10: Export the response and request details as Markdown.
def save_response(prompt, result):
    directory = Path("responses")
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_path = directory / f"response_{timestamp}.md"
    markdown_content = f"""# AI Technical Assistant Response

## Request Information

- Model: {MODEL}
- Mode: {result['mode']}
- Generated at: {datetime.now().isoformat()}
- Response time: {result['total_time']:.3f} seconds

## User Prompt

{prompt}

## AI Response

{result['text']}
"""
    file_path.write_text(markdown_content, encoding="utf-8")
    return file_path

# STEP 11: Display the session dashboard.
def display_session():
    print("\n=== Session Dashboard ===")
    print("Total Requests:", session["requests"])
    print("Streaming Requests:", session["streaming_requests"])
    print("Non-Streaming Requests:", session["normal_requests"])
    print("Recorded Total Tokens:", session["total_tokens"])
    print(f"Recorded Estimated Cost: ${session['total_cost']:.6f}")
    print("Requests Without Usage:", session["missing_usage"])
    if session["requests"] > 0:
        average_time = session["total_time"] / session["requests"]
        print(f"Average Response Time: {average_time:.3f}s")

# STEP 12: Run the continuous menu.
print("=== Real-Time AI Technical Assistant ===")
while True:
    print("\n1. Streaming Response")
    print("2. Non-Streaming Response")
    print("3. View Session Statistics")
    print("4. Exit")
    choice = input("Enter your choice: ").strip()

    # STEP 13: Handle menu actions and invalid selections.
    if choice == "4":
        display_session()
        print("Application closed.")
        break
    if choice == "3":
        display_session()
        continue
    if choice not in ["1", "2"]:
        print("Invalid selection.")
        continue

    # STEP 14: Read and validate the prompt.
    prompt = input("Enter your prompt: ").strip()
    if not prompt:
        print("Prompt cannot be empty.")
        continue

    # STEP 15: Execute the selected mode.
    try:
        result = generate_streaming(prompt) if choice == "1" else generate_normal(prompt)
    except KeyboardInterrupt:
        # Interrupted requests may still incur charges.
        print("\nGeneration interrupted; usage may be unrecorded.")
        continue

    # STEP 16: Process the returned response and metrics.
    display_statistics(result)
    update_session(result)

    # STEP 17: Optionally export the generated text.
    if input("Save response as Markdown? (y/n): ").strip().lower() == "y":
        file_path = save_response(prompt, result)
        print("Response saved to:", file_path)
```

Run: `python 01_basics/23_realtime_ai_assistant.py`

### Example console output

```text
=== Real-Time AI Technical Assistant ===
1. Streaming Response
2. Non-Streaming Response
3. View Session Statistics
4. Exit
Enter your choice: 1
Enter your prompt: Explain dependency injection.
--- Streaming AI Response ---
Dependency injection provides dependencies externally...
--- Request Statistics ---
Response Mode: streaming
Total Response Time: 4.320s
Time to First Text: 0.840s
Chunks Received: 24
Input Tokens: 45
Output Tokens: 320
Thinking Tokens: 100
Total Tokens: 465
Estimated API Cost: $0.000641
Save response as Markdown? (y/n): y
```

### 💰 Cost formula

`estimated_cost = input_tokens / 1_000_000 * input_rate + (output_tokens + thinking_tokens) / 1_000_000 * output_rate`

Example: 45 input tokens at $0.25/M and 420 billable output tokens at $1.50/M = $0.00064125. Rates are hypothetical; caching, tool charges, taxes and free-tier allowances are excluded.

### Example session dashboard

| Requests | Recorded tokens | Estimated cost | Average time |
|---:|---:|---:|---:|
| 10 | 12,450 | $0.0142 | 4.8 s |

```mermaid
pie title Illustrative request distribution
    "Streaming" : 7
    "Buffered" : 3
```

## Performance experiment

Use the same prompt in both modes: **Explain headless CMS architecture using Contentstack and Next.js with practical examples.** Repeat 3–5 times per mode, keeping configuration constant. Record output lengths as well as latency because responses can vary.

| Metric | Streaming | Buffered |
|---|---|---|
| First visible text | ___ | Full response wait |
| Total time | ___ | ___ |
| Input tokens | ___ | ___ |
| Output tokens | ___ | ___ |
| Estimated cost | ___ | ___ |

Do not infer a universal speed advantage from a single request.

## Production architecture

```mermaid
flowchart TD
    A[Next.js chat interface] <-->|HTTP stream or SSE| B[FastAPI backend]
    B <--> C[Agent orchestration and tools]
    C <--> D[Google Gen AI SDK]
    D <--> E[Gemini model]
```

| Technology | Purpose |
|---|---|
| HTTP streaming | Incremental response delivery |
| SSE | Server-to-client event stream |
| WebSockets | Bidirectional communication |
| Async generators | Asynchronous incremental processing |
| FastAPI StreamingResponse | Streaming backend response |
| JavaScript ReadableStream | Consume streamed frontend data |

### Application to our CMS Content Validation Agent

```mermaid
flowchart TD
    A[Extract reference document] --> B[Extract authored webpage]
    B --> C[Check HTML formatting and links]
    C --> D[Compare meaning and translations]
    D --> E[Generate validation report]
```

LLM text streaming delivers generated text. Agent event streaming delivers application-generated progress, tool results and task status. Gemini text chunks alone do not indicate that a tool or validation step has completed. Use deterministic Python checks for HTML tags and links, and AI for semantic comparison.

## Revision cheat sheet

| Concept | Remember |
|---|---|
| `generate_content_stream()` | One request, iterable response objects |
| `yield` | Pause generator and produce a value |
| `end=""` | Do not insert extra newlines |
| `flush=True` | Write terminal output immediately |
| `time.sleep()` | Simulate delays |
| `time.perf_counter()` | Measure elapsed time |
| `list.append()` | Collect chunks |
| `"".join(chunks)` | Reconstruct exact text |
| `usage_metadata` | Retain latest available, do not sum snapshots |
| `model_validate_json()` | Validate complete accumulated JSON |
| `KeyboardInterrupt` | Handle manual interruption |
| `Path.write_text()` | Export response |

### Quick revision questions

<details><summary>Does streaming reduce token cost automatically?</summary>
No. Delivery mode does not inherently reduce token usage or applicable token rates.
</details>
<details><summary>Why not parse each JSON chunk independently?</summary>
A chunk may contain incomplete JSON. Join all text before validation unless using a dedicated incremental parser.
</details>
<details><summary>Is chunk count the same as token count?</summary>
No. Chunks may contain several tokens, partial text or metadata only.
</details>
<details><summary>What happens when the user interrupts generation?</summary>
The client may stop consuming output, but provider-side work may already have occurred. Final usage may be missing and charges may still apply.
</details>
<details><summary>What is the difference between first-text latency and total latency?</summary>
First-text latency measures when visible text begins; total latency measures when the stream ends.
</details>

## Practical assignment

### 🎯 Build an AI Streaming Playground

**File:** `01_basics/24_ai_streaming_playground.py`

| Requirement | Expected implementation |
|---|---|
| Dynamic prompts | Continuous console input |
| Modes | Streaming/buffered, text/structured JSON |
| Temperature and output limit | User-configurable, validated against supported ranges |
| Input token validation | `count_tokens()` before generation |
| Performance | First-text latency and total time |
| Cost | Per-request and cumulative estimates |
| Session budget | Estimated $0.05 maximum; reject requests exceeding remaining estimated budget |
| Export | Markdown for text, JSON for validated structured data |
| Exit | Final session dashboard |

```text
=== AI Streaming Playground ===
1. Streaming Text Response
2. Non-Streaming Text Response
3. Streaming Structured JSON
4. Non-Streaming Structured JSON
5. View Session Dashboard
6. Exit
```

<details><summary>Hint 1 — Reusable streaming function</summary>

```python
def generate_stream(prompt, config):
    # Assumes client and MODEL are initialized.
    chunks = []
    for chunk in client.models.generate_content_stream(
        model=MODEL, contents=prompt, config=config
    ):
        if chunk.text:
            chunks.append(chunk.text)
            print(chunk.text, end="", flush=True)
    return "".join(chunks)
```

Extend this function to retain usage metadata and timing.
</details>

<details><summary>Hint 2 — Dynamic generation configuration</summary>

```python
# Assumes types, TechnicalTopic and validated user settings are defined.
settings = {"temperature": temperature, "max_output_tokens": max_tokens}
if structured_mode:
    settings.update(response_mime_type="application/json", response_schema=TechnicalTopic)
config = types.GenerateContentConfig(**settings)
```
</details>

<details><summary>Hint 3 — Validate accumulated JSON</summary>

```python
# Assumes TechnicalTopic and full_response are defined.
if structured_mode:
    result = TechnicalTopic.model_validate_json(full_response)
    print(result.model_dump_json(indent=2))
```
</details>

<details><summary>Hint 4 — Estimated budget guard</summary>

```python
# Assumes estimated_input, max_tokens and rates are defined.
estimated_max_cost = (estimated_input * INPUT_PRICE + max_tokens * OUTPUT_PRICE) / 1_000_000
remaining_budget = 0.05 - session["total_cost"]
if estimated_max_cost > remaining_budget:
    print("Insufficient estimated session budget.")
```

Include system instructions and schema overhead in the input estimate where possible. Verify how the selected model accounts for thinking tokens. This is not a guaranteed billing cap.
</details>

### Acceptance tests

- [ ] Text streams progressively without inserted newlines.
- [ ] Buffered mode returns a complete response.
- [ ] Structured modes validate the complete JSON before export.
- [ ] Empty input and invalid settings are rejected.
- [ ] Usage is recorded once per request, not once per chunk.
- [ ] Estimated budget prevents oversized requests.
- [ ] Missing usage is reported rather than treated as free.
- [ ] Exit prints cumulative statistics.

## Repository structure

```text
ai-agent-development/
├── docs/
│   ├── LESSON-04.md
│   ├── LESSON-05.md
│   └── LESSON-06.md
├── 01_basics/
│   ├── ... (earlier lessons 01–17)
│   ├── 18_basic_streaming.py
│   ├── 19_generator_basics.py
│   ├── 20_stream_accumulator.py
│   ├── 21_stream_performance.py
│   ├── 22_structured_streaming.py
│   ├── 23_realtime_ai_assistant.py
│   └── 24_ai_streaming_playground.py
├── reports/
├── responses/
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

Recommended `.gitignore` additions:

```gitignore
.env
.venv/
__pycache__/
reports/
responses/
ai_response.txt
```

## Learning checklist

- [ ] Understand streaming versus buffered generation.
- [ ] Understand response chunks.
- [ ] Implement basic Gemini streaming.
- [ ] Understand generators and `yield`.
- [ ] Accumulate response text.
- [ ] Measure first-text latency and total time.
- [ ] Track streaming token consumption.
- [ ] Validate streamed JSON using Pydantic.
- [ ] Build the Real-Time AI Technical Assistant.
- [ ] Complete the AI Streaming Playground assignment.

## References and next steps

- [Gemini text generation](https://ai.google.dev/gemini-api/docs/text-generation)
- [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/)
- [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output)
- [Python generators](https://docs.python.org/3/tutorial/classes.html#generators)
- [Python performance timer](https://docs.python.org/3/library/time.html#time.perf_counter)
- [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)

### Limitations

These are synchronous educational examples, not production-ready implementations. Live API calls have not been tested. Pricing and performance figures are illustrative. The project adds a missing-usage counter compared with the original lesson, but does not implement comprehensive API exceptions, retries, finish-reason enforcement, persistent memory or async streaming. Interrupted or incomplete requests may incur unrecorded charges. Do not send confidential CMS content without authorization.

### Next lesson

**Lesson 07 — Exception Handling, Rate Limits & Retry Mechanisms:** API errors (429, 503, authentication failures), timeouts, exponential backoff, logging and reusable service layers. Then Phase 3 covers conversation history and memory, followed by function calling, agent loops, RAG, LangGraph/MCP and production architecture.

> **Key takeaway:** Streaming improves responsiveness by delivering partial output while the application accumulates, validates and monitors the complete response.

---

[← Previous lesson: Structured Output](LESSON-05.md) · **Next: Exception Handling & Retries**
