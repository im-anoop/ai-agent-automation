# 🛡️ Lesson 07 — Exception Handling, Rate Limits & Retry Mechanisms

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Gemini](https://img.shields.io/badge/Gemini-API-4285F4) ![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063) ![Phase](https://img.shields.io/badge/Phase_02-LLM_Fundamentals-blue) ![Level](https://img.shields.io/badge/Level-Beginner-green)

> **AI Agent Development Journey** · Python + Google Gen AI SDK
>
> **Goal:** Build resilient AI applications that classify failures, retry safely, validate responses and report operational statistics.

## 📊 Learning dashboard

| Lesson | Topic | Status |
|---|---|---|
| 01 | [API fundamentals](LESSON-01.md) | ✅ Covered |
| 02 | [Prompt engineering](LESSON-02.md) | ✅ Covered |
| 03 | [Generation configuration](LESSON-03.md) | ✅ Covered |
| 04 | [Tokens and API costs](LESSON-04.md) | ✅ Covered |
| 05 | [Structured JSON and Pydantic](LESSON-05.md) | ✅ Covered |
| 06 | [Streaming responses](LESSON-06.md) | ✅ Covered |
| 07 | Exception handling, rate limits and retries | 📖 Current |

**Phase 2 curriculum coverage: 7/7 (100%).** Practical mastery requires completing the exercises.

## 📚 Table of contents

- [Learning objectives](#learning-objectives)
- [Exception fundamentals](#exception-fundamentals)
- [Setup](#setup)
- [Practical 1 — Python exceptions](#practical-1--python-exceptions)
- [Practical 2 — Gemini errors](#practical-2--gemini-errors)
- [Rate limits and retry strategies](#rate-limits-and-retry-strategies)
- [Practical 3 — Retry simulation](#practical-3--retry-simulation)
- [Practical 4 — SDK retries and timeouts](#practical-4--sdk-retries-and-timeouts)
- [Practical 5 — Structured response validation](#practical-5--structured-response-validation)
- [Practical 6 — Interrupted streaming](#practical-6--interrupted-streaming)
- [Logging](#logging)
- [Practical project](#practical-project)
- [Production resilience](#production-resilience)
- [Revision cheat sheet](#revision-cheat-sheet)
- [Practical assignment](#practical-assignment)
- [Repository structure](#repository-structure)
- [Learning checklist](#learning-checklist)
- [References and next steps](#references-and-next-steps)

## Learning objectives

Understand Python exceptions, HTTP errors, quotas, throttling, exponential backoff, jitter, timeouts, structured output validation, streaming interruption, logging, custom exceptions, dataclasses and reusable service architecture. Distinguish safe retries from operations that could duplicate external side effects.

## Exception fundamentals

Without handling, an API exception can terminate a console application. With handling, the application can classify the failure, recover when appropriate or return a friendly error.

```mermaid
flowchart TD
    A[User prompt] --> B[Gemini request]
    B --> C{Success?}
    C -->|Yes| D[Validate response]
    C -->|No| E[Classify exception]
    E --> F{Retryable and attempts remain?}
    F -->|Yes| G[Backoff and jitter]
    G --> B
    F -->|No| H[Report failure]
    D --> I[Business logic]
```

| Python | Meaning | C# equivalent |
|---|---|---|
| `try` | Execute potentially failing code | `try` |
| `except` | Handle exception | `catch` |
| `else` | Run if try succeeds | Code after successful try |
| `finally` | Cleanup on exit | `finally` |
| `raise` | Raise or re-raise | `throw` |
| `raise X from error` | Preserve original cause | Inner exception |

Common exceptions: `ValueError`, `TypeError`, `KeyError`, `AttributeError`, `FileNotFoundError`, `ZeroDivisionError`, `TimeoutError`, `ConnectionError`, Pydantic `ValidationError`, and `KeyboardInterrupt` (not a subclass of `Exception`). Catch specific exceptions before general ones.

## Setup

Use the existing virtual environment and `.env` with `GEMINI_API_KEY`. Python 3.10+ is required for union type syntax used here.

```bash
pip install google-genai python-dotenv "pydantic>=2,<3" httpx
pip freeze > requirements.txt
```

All API examples retain your existing model identifier `gemini-3.5-flash-lite`. SDK features depend on the installed version; check your environment if a configuration field is unavailable.

## Practical 1 — Python exceptions

**File:** `01_basics/25_exception_basics.py`

```python
print("=== Python Exception Handling ===")

# STEP 1: Execute operations that can fail.
try:
    number1 = int(input("Enter first number: "))
    number2 = int(input("Enter second number: "))
    result = number1 / number2

# STEP 2: Handle specific input and arithmetic errors.
except ValueError:
    print("Please enter valid integers.")
except ZeroDivisionError:
    print("Cannot divide by zero.")

# STEP 3: Use result only if the try block succeeded.
else:
    print("Result:", result)

# STEP 4: Run cleanup regardless of success or failure.
finally:
    print("Operation completed.")
```

Test `10, 2` → `5.0`; `10, 0` → handled division error; `hello, 2` → handled conversion error.

## Practical 2 — Gemini errors

```mermaid
flowchart TD
    A[Exception] --> B[APIError]
    B --> C[ClientError]
    B --> D[ServerError]
    C --> E[400 / 403 / 429]
    D --> F[500 / 503]
```

| HTTP | Meaning | Retry policy |
|---|---|---|
| 400 | Invalid request | No |
| 401 | Authentication failure | No |
| 403 | Permission denied | No |
| 404 | Resource or model missing | No |
| 408 | Request timeout | Bounded retry |
| 429 | Rate limit or quota exhaustion | Conditional; daily quota may require waiting |
| 500 | Internal error | Bounded retry |
| 502 | Bad gateway | Bounded retry |
| 503 | Service unavailable | Bounded retry |
| 504 | Gateway timeout | Bounded retry |

`errors.APIError` exposes fields such as `code`, `status`, `message` and `details`. Do not expose raw request details or secrets in production logs.

**File:** `01_basics/26_gemini_error_handling.py`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors

# STEP 1: Validate credentials before starting.
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing.")

# STEP 2: Initialize client and friendly error messages.
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"
messages = {
    400: "Invalid request or configuration.",
    401: "Authentication failed.",
    403: "Check API permissions.",
    404: "Model or resource not found.",
    429: "Rate limit or quota exceeded."
}

# STEP 3: Keep the application running after handled failures.
try:
    while True:
        prompt = input("Enter prompt (exit to quit): ").strip()
        if prompt.lower() == "exit":
            break
        if not prompt:
            print("Prompt cannot be empty.")
            continue
        try:
            response = client.models.generate_content(
                model=MODEL, contents=prompt
            )
            print(response.text or "No visible response.")
        except errors.ClientError as error:
            print(error.code, messages.get(error.code, "Request rejected."))
        except errors.ServerError as error:
            print(error.code, "Gemini service temporarily unavailable.")
        except errors.APIError as error:
            print("API request failed:", error.code)
        except Exception as error:
            # Avoid displaying sensitive exception payloads.
            print("Unexpected error:", type(error).__name__)
finally:
    client.close()
```

## Rate limits and retry strategies

| Metric | Meaning |
|---|---|
| RPM | Requests per minute |
| TPM | Tokens per minute (provider-defined counted tokens) |
| RPD | Requests per day |

Actual limits depend on model, project and tier. Check Google AI Studio. A 429 may indicate a short-term rate limit or exhausted quota; repeated requests cannot fix a depleted daily quota.

| Concept | Responsibility |
|---|---|
| Rate limiting | Restrict permitted requests |
| Throttling | Pace outgoing requests |
| Retry | Repeat a failed operation |
| Timeout | Limit waiting on an operation |
| Quota | Resource allowance |

For an illustrative 15 RPM limit, spacing sequential calls by `60 / 15 = 4` seconds reduces request bursts but does not enforce project-wide or token quotas.

| Strategy | Example delays |
|---|---|
| Immediate | 0, 0, 0 seconds |
| Fixed | 2, 2, 2 seconds |
| Linear | 2, 4, 6 seconds |
| Exponential | 1, 2, 4 seconds |
| Full jitter | Random between zero and each capped exponential delay |

**Formula:** `cap = min(max_delay, base_delay * 2 ** (retry_number - 1))`; `wait = random.uniform(0, cap)`.

| Attempt | Maximum wait before attempt (base 1s) |
|---|---:|
| 1 | 0s |
| 2 | 1s |
| 3 | 2s |
| 4 | 4s |
| 5 | 8s |

Five attempts means four retries and at most 15 seconds of backoff in this example, excluding API execution and server-directed delays. Jitter helps prevent synchronized retry storms.

## Practical 3 — Retry simulation

**File:** `01_basics/27_retry_simulation.py` — no API calls or token costs.

```python
import random
import time

MAX_ATTEMPTS = 5
BASE_DELAY = 1
MAX_DELAY = 30

# STEP 1: Define a simulated transient failure.
class TemporaryAPIError(Exception):
    pass

# STEP 2: Fail twice, then succeed.
def simulate_api_call(attempt):
    if attempt < 3:
        raise TemporaryAPIError("503 Service Unavailable")
    return "API request completed successfully."

# STEP 3: Retry only within the configured attempt limit.
for attempt in range(1, MAX_ATTEMPTS + 1):
    try:
        print(f"Attempt {attempt}/{MAX_ATTEMPTS}")
        print(simulate_api_call(attempt))
        break
    except TemporaryAPIError as error:
        print(error)
        if attempt == MAX_ATTEMPTS:
            print("Maximum attempts reached.")
            break
        # STEP 4: Calculate capped exponential backoff with full jitter.
        cap = min(MAX_DELAY, BASE_DELAY * 2 ** (attempt - 1))
        wait = random.uniform(0, cap)
        print(f"Retrying in {wait:.2f} seconds...")
        time.sleep(wait)
```

Expected: attempts 1 and 2 fail; attempt 3 succeeds. Delays vary randomly.

## Practical 4 — SDK retries and timeouts

**File:** `01_basics/28_sdk_retry_configuration.py`

```python
import os
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv()

# STEP 1: Let the SDK own the retry policy.
retry_options = types.HttpRetryOptions(
    attempts=4,                 # Includes the initial attempt.
    initial_delay=1.0,          # Seconds.
    max_delay=30.0,
    exp_base=2.0,
    jitter=1.0,                 # SDK-specific randomization factor.
    http_status_codes=[408, 429, 500, 502, 503, 504]
)

# STEP 2: Configure HTTP timeout in milliseconds.
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        timeout=30000, retry_options=retry_options
    )
)

# STEP 3: Handle the final failure after SDK retries.
try:
    prompt = input("Enter prompt: ").strip()
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt
    )
    print(response.text or "No visible response.")
except errors.APIError as error:
    print("API request failed:", error.code)
except httpx.TimeoutException:
    print("Request timed out.")
except httpx.TransportError:
    print("Network communication failed.")
finally:
    client.close()
```

> [!WARNING]
> Do not stack SDK and application retries unintentionally. Four attempts at each layer could produce 16 underlying attempts. SDK behavior varies by version. A transport timeout is not an overall deadline across retries.

| Timeout | Purpose |
|---|---|
| Connect | Establish connection |
| Read | Wait for incoming data |
| Write | Send request data |
| Overall deadline | Bound entire operation, including retries |

## Practical 5 — Structured response validation

HTTP success does not guarantee a usable response. Check text, finish reason and schema before executing business logic.

```mermaid
flowchart TD
    A[HTTP success] --> B{Text available?}
    B -->|No| E[Reject response]
    B -->|Yes| C{Finish reason STOP?}
    C -->|No| E
    C -->|Yes| D{Pydantic validation passes?}
    D -->|No| E
    D -->|Yes| F[Business logic]
```

**File:** `01_basics/29_structured_error_handling.py`

```python
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel, ValidationError

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# STEP 1: Define the expected application contract.
class TechnicalTopic(BaseModel):
    topic: str
    definition: str
    advantages: list[str]
    practical_example: str

# STEP 2: Request schema-constrained JSON.
try:
    topic = input("Enter technical topic: ").strip()
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Explain {topic}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TechnicalTopic,
            max_output_tokens=2048
        )
    )
    # STEP 3: Reject missing or incomplete generation.
    if not response.text:
        raise ValueError("Empty response.")
    if not response.candidates or response.candidates[0].finish_reason != types.FinishReason.STOP:
        raise ValueError("Generation did not finish normally.")

    # STEP 4: Validate before processing.
    result = TechnicalTopic.model_validate_json(response.text)
    print(result.model_dump_json(indent=2))
except ValidationError as error:
    print("Invalid structured response.")
    for issue in error.errors():
        print("Field:", issue["loc"], "Type:", issue["type"])
except errors.APIError as error:
    print("API error:", error.code)
except ValueError as error:
    print("Response error:", error)
finally:
    client.close()
```

Do not blindly retry invalid JSON, safety blocks or token truncation. Fix the configuration or schema where appropriate. Pydantic validates structure, not factual accuracy.

## Practical 6 — Interrupted streaming

| Scenario | Action |
|---|---|
| Transient failure before visible output | Bounded retry may be appropriate |
| Failure after visible output | Mark incomplete; do not silently append a new generation |
| Invalid streamed JSON | Reject before business logic |
| User cancellation | Stop and close stream |
| MAX_TOKENS | Mark truncated |
| Safety termination | Do not blindly retry |

**File:** `01_basics/30_stream_error_handling.py`

```python
import os
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=1)
    )
)

# STEP 1: Track partial text and terminal status separately.
chunks = []
finish_reason = None
completed = False
stream = None

try:
    # STEP 2: Consume the stream and remember the latest finish reason.
    prompt = input("Enter prompt: ").strip()
    stream = client.models.generate_content_stream(
        model="gemini-3.5-flash-lite", contents=prompt
    )
    for chunk in stream:
        if chunk.text:
            chunks.append(chunk.text)
            print(chunk.text, end="", flush=True)
        if chunk.candidates:
            reason = chunk.candidates[0].finish_reason
            if reason is not None:
                finish_reason = reason
    # STEP 3: Only a normally completed stream is usable.
    completed = finish_reason == types.FinishReason.STOP and bool(chunks)
except errors.APIError as error:
    print("\nAPI error:", error.code)
except httpx.TransportError:
    print("\nNetwork connection interrupted.")
except KeyboardInterrupt:
    print("\nGeneration cancelled.")
finally:
    # STEP 4: Release resources and label partial output.
    try:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    finally:
        client.close()
    full_response = "".join(chunks)
    print("\nCompleted:", completed)
    print("Finish reason:", finish_reason)
    print("Characters received:", len(full_response))
    if not completed:
        print("Incomplete response: do not execute downstream actions.")
```

## Logging

| Level | Purpose |
|---|---|
| DEBUG | Detailed diagnostics |
| INFO | Normal execution |
| WARNING | Retry or potential issue |
| ERROR | Failed operation |
| CRITICAL | Severe failure |

```python
import logging
from pathlib import Path

# Configure once at the application entry point.
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler("logs/application.log", encoding="utf-8"),
              logging.StreamHandler()]
)
logging.info("Application started.")
logging.warning("Retry scheduled.")
logging.error("Request failed.")
```

Never log credentials, authentication headers or confidential CMS content unnecessarily. Use rotating logs and retention controls in production.

## Practical project

### 🏗️ Resilient Gemini API service

```mermaid
flowchart TD
    A[Console application] --> B[GeminiService]
    B --> C[Input validation]
    C --> D[Retry controller]
    D --> E[Gemini API]
    E -->|Transient failure| F[Backoff and jitter]
    F --> D
    E -->|Permanent failure| G[Custom exception]
    E -->|Success| H[Response validation]
    H --> I[GeminiResult DTO]
    I --> A
    G --> A
    D --> J[Logger]
```

Create `services/__init__.py` as an empty file and `services/gemini_service.py` as follows. The service handles non-streaming text generation; structured and streaming extensions are assignment work.

```python
import os
import time
import random
import logging
import httpx
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

# STEP 1: Module logger; the application configures its handlers.
logger = logging.getLogger(__name__)

# STEP 2: Application-specific exception hierarchy.
class GeminiServiceError(Exception):
    """Base service failure."""

class RetryExhaustedError(GeminiServiceError):
    """All permitted attempts failed."""

class InvalidResponseError(GeminiServiceError):
    """Response cannot safely be processed."""

# STEP 3: Standardized result DTO (not runtime schema validation).
@dataclass
class GeminiResult:
    text: str
    attempts: int
    elapsed_time: float
    input_tokens: int | None
    output_tokens: int | None
    thinking_tokens: int | None
    total_tokens: int | None

class GeminiService:
    RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}

    # STEP 4: Validate configuration and initialize one reusable client.
    def __init__(self, model="gemini-3.5-flash-lite", max_attempts=4,
                 base_delay=1.0, max_delay=30.0):
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise GeminiServiceError("GEMINI_API_KEY is missing.")
        if max_attempts < 1 or base_delay < 0 or max_delay < 0:
            raise ValueError("Invalid retry configuration.")
        self.model = model
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        # Disable additional SDK attempts: this service owns retries.
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=30000,
                retry_options=types.HttpRetryOptions(attempts=1)
            )
        )
        logger.info("Gemini service initialized.")

    # STEP 5: Classify only selected transient errors as retryable.
    def is_retryable(self, error):
        if isinstance(error, errors.APIError):
            return error.code in self.RETRYABLE_CODES
        return isinstance(error, (httpx.TimeoutException,
                                  httpx.NetworkError,
                                  httpx.RemoteProtocolError))

    # STEP 6: Calculate full jitter and respect Retry-After if exposed.
    def calculate_delay(self, attempt, error):
        cap = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        delay = random.uniform(0, cap)
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None) or {}
        retry_after = headers.get("Retry-After")
        if retry_after is not None:
            try:
                seconds = float(retry_after)
            except (ValueError, TypeError):
                # HTTP also permits a date rather than a seconds value.
                try:
                    date = parsedate_to_datetime(retry_after)
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=timezone.utc)
                    seconds = (date - datetime.now(timezone.utc)).total_seconds()
                except (ValueError, TypeError, OverflowError):
                    seconds = 0
            delay = max(delay, seconds)
        return delay

    # STEP 7: Convert provider errors into safe application messages.
    def get_error_message(self, error):
        if isinstance(error, errors.APIError):
            messages = {400: "Invalid API request.", 401: "Authentication failed.",
                        403: "API access denied.", 404: "Resource not found.",
                        429: "Rate limit or quota exceeded.",
                        500: "Internal server error.",
                        503: "Gemini temporarily unavailable."}
            return messages.get(error.code, f"Gemini API error: {error.code}")
        if isinstance(error, httpx.TimeoutException):
            return "API request timed out."
        return "Network communication failed."

    # STEP 8: Validate inputs and construct generation configuration.
    def generate(self, prompt, system_instruction="You are a helpful assistant.",
                 temperature=1.0, max_output_tokens=2048):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if not 0 <= temperature <= 2 or max_output_tokens <= 0:
            raise ValueError("Invalid generation configuration.")
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )
        start = time.perf_counter()

        # STEP 9: Execute a bounded retry loop.
        for attempt in range(1, self.max_attempts + 1):
            logger.info("Generation attempt %s/%s", attempt, self.max_attempts)
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                # STEP 10: Reject empty or incomplete results without retry.
                text = response.text
                if not text:
                    raise InvalidResponseError("No visible response.")
                if not response.candidates or response.candidates[0].finish_reason != types.FinishReason.STOP:
                    raise InvalidResponseError("Generation did not finish normally.")

                # STEP 11: Extract usage from the successful attempt only.
                usage = response.usage_metadata
                result = GeminiResult(
                    text=text, attempts=attempt,
                    elapsed_time=time.perf_counter() - start,
                    input_tokens=usage.prompt_token_count if usage else None,
                    output_tokens=usage.candidates_token_count if usage else None,
                    thinking_tokens=usage.thoughts_token_count if usage else None,
                    total_tokens=usage.total_token_count if usage else None
                )
                logger.info("Generation completed in %.3fs", result.elapsed_time)
                return result
            except (errors.APIError, httpx.TransportError) as error:
                # STEP 12: Stop immediately on permanent errors.
                message = self.get_error_message(error)
                logger.warning("Attempt %s failed: %s", attempt, message)
                if not self.is_retryable(error):
                    raise GeminiServiceError(message) from error
                if attempt == self.max_attempts:
                    raise RetryExhaustedError(f"All attempts failed. {message}") from error

                # STEP 13: Do not retry earlier than server instructions.
                delay = self.calculate_delay(attempt, error)
                if delay > self.max_delay:
                    raise GeminiServiceError("Retry requires a longer wait.") from error
                logger.info("Retrying in %.2fs", delay)
                time.sleep(delay)

    # STEP 14: Release client resources when application exits.
    def close(self):
        self.client.close()
        logger.info("Gemini service closed.")
```

`@dataclass` generates a constructor and other convenience methods; unlike Pydantic it does not enforce runtime field types. `self` refers to the instance, `__init__` initializes it, and `raise ... from error` preserves the original cause. The service owns API integration; the console owns presentation and session statistics, similar to separation of concerns in .NET and Sitecore Helix.

### 💻 Resilient AI Technical Assistant

**File:** `01_basics/31_resilient_ai_assistant.py`

```python
import logging
from pathlib import Path
from services.gemini_service import (
    GeminiService, GeminiServiceError, RetryExhaustedError, InvalidResponseError
)

# STEP 1: Configure logging once at the application boundary.
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler("logs/application.log", encoding="utf-8"),
              logging.StreamHandler()]
)
logger = logging.getLogger(__name__)
SYSTEM_INSTRUCTION = """You are a senior software development instructor.
Explain concepts clearly with practical Python, C#, Sitecore, Contentstack
and Next.js examples when relevant. Keep answers accurate and structured."""

# STEP 2: Track logical requests, not individual network attempts.
session = dict(requests=0, successful_requests=0, failed_requests=0,
               cancelled_requests=0, successful_retries=0,
               recorded_tokens=0, missing_usage=0)

def display_session():
    # STEP 3: Report counts and avoid division by zero.
    print("\n=== Session Statistics ===")
    for key, value in session.items():
        print(key.replace("_", " ").title() + ":", value)
    if session["requests"]:
        rate = session["successful_requests"] / session["requests"] * 100
        print(f"Success rate: {rate:.2f}%")


def main():
    # STEP 4: Initialize service and handle configuration failures.
    try:
        service = GeminiService(max_attempts=4, base_delay=1, max_delay=30)
    except (GeminiServiceError, ValueError) as error:
        print("Startup failed:", error)
        return

    print("=== Resilient AI Technical Assistant ===")
    print("Type stats for statistics or exit to quit.")
    try:
        # STEP 5: Read commands continuously.
        while True:
            prompt = input("\nEnter prompt: ").strip()
            if prompt.lower() == "exit":
                break
            if prompt.lower() == "stats":
                display_session()
                continue
            if not prompt:
                print("Prompt cannot be empty.")
                continue
            session["requests"] += 1
            try:
                # STEP 6: Delegate API calls and retries to the service.
                result = service.generate(prompt, system_instruction=SYSTEM_INSTRUCTION,
                                          temperature=1.0, max_output_tokens=2048)
                session["successful_requests"] += 1
                session["successful_retries"] += result.attempts - 1
                if result.total_tokens is None:
                    session["missing_usage"] += 1
                else:
                    session["recorded_tokens"] += result.total_tokens

                # STEP 7: Display response and operational metadata.
                print("\n--- AI Response ---\n", result.text)
                print("Attempts:", result.attempts)
                print(f"Elapsed time: {result.elapsed_time:.3f}s")
                print("Input tokens:", result.input_tokens)
                print("Output tokens:", result.output_tokens)
                print("Thinking tokens:", result.thinking_tokens)
                print("Total tokens:", result.total_tokens)
            except RetryExhaustedError as error:
                session["failed_requests"] += 1
                print("Service unavailable:", error)
                logger.error("Retry limit exhausted.")
            except InvalidResponseError as error:
                session["failed_requests"] += 1
                print("Invalid response:", error)
            except (GeminiServiceError, ValueError) as error:
                session["failed_requests"] += 1
                print("Request failed:", error)
            except KeyboardInterrupt:
                session["cancelled_requests"] += 1
                print("\nRequest cancelled.")
    except (KeyboardInterrupt, EOFError):
        print("\nApplication stopped.")
    finally:
        # STEP 8: Always close resources and report session statistics.
        service.close()
        display_session()

if __name__ == "__main__":
    main()
```

Run from the repository root to resolve the `services` package:

```bash
python -m 01_basics.31_resilient_ai_assistant
```

### 📈 Example output (illustrative)

```text
Enter prompt: Explain Sitecore Helix.
INFO | Generation attempt 1/4
WARNING | Attempt 1 failed: Gemini temporarily unavailable.
INFO | Retrying in 0.85s
INFO | Generation attempt 2/4
INFO | Generation completed in 4.280s
Attempts: 2
Input tokens: 65
Output tokens: 280
Thinking tokens: 100
Total tokens: 445
```

| Session metric | Example |
|---|---:|
| Logical requests | 20 |
| Successful | 18 |
| Failed | 2 |
| Success rate | 90% |
| Retries on successful requests | 5 |
| Recorded tokens | 18,450 |

These are not live benchmarks. Failed and cancelled attempts can consume tokens; recorded usage is not a complete billing ledger.

## Production resilience

### Circuit breaker

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: Failure threshold reached
    Open --> HalfOpen: Cooldown ends
    HalfOpen --> Closed: Probe succeeds
    HalfOpen --> Open: Probe fails
```

Closed allows requests, Open blocks them temporarily, Half-open allows limited probes. A sample policy is five consecutive transient failures and a 60-second cooldown. This pattern is conceptual here, not implemented.

### Idempotency and agent tools

An idempotent operation has the same intended effect when repeated. Reading a CMS entry is generally safe to retry; creating an entry, sending email or publishing content can duplicate effects. Verify external state and use idempotency keys where supported before retrying side-effecting tools. Never execute incomplete streamed tool arguments.

### Limitations

Synchronous examples only. No distributed quota enforcement, circuit breaker implementation, overall deadline, async execution or persistent monitoring. The custom retry policy treats 429 as potentially transient but does not fully distinguish daily quota exhaustion; it stops after bounded attempts. Retry-After handling depends on headers being exposed by the SDK; provider-specific retry hints are not parsed. Failed-attempt usage is not fully tracked. Live API execution has not been tested. The code assumes the installed SDK supports the documented retry options.

## Revision cheat sheet

| Concept | Remember |
|---|---|
| 400 / 403 / 404 | Fix configuration or permissions, not retries |
| 429 | Rate limit or quota; retry conditionally |
| 503 | Temporary unavailability; bounded retry |
| Backoff | Increasing capped delay |
| Jitter | Randomizes delays to reduce synchronized retries |
| Attempts | Initial call plus retries |
| Timeout | Transport waiting limit, not necessarily overall deadline |
| Pydantic | Validate complete JSON before business logic |
| Streaming | Partial output is not a completed result |
| Logging | Record safe operational metadata |
| Circuit breaker | Protect service from repeated failures |
| Idempotency | Repeated operation has same intended effect |
| Dataclass | Lightweight result DTO |
| Exception chaining | Preserve original failure cause |

<details><summary>Q1. Why not retry every API error?</summary>

Permanent errors require corrective action. Retrying them wastes time and may consume quota or money.
</details>
<details><summary>Q2. Why combine backoff and jitter?</summary>

Backoff reduces request pressure; jitter distributes retries across clients.
</details>
<details><summary>Q3. Why not retry after partial streaming output?</summary>

A new generation may differ or duplicate text. Mark the first response incomplete and explicitly restart if appropriate.
</details>
<details><summary>Q4. Why separate service and application layers?</summary>

Centralized API configuration, retry logic and response validation improve reuse and testability.
</details>
<details><summary>Q5. Can a failed request still cost money?</summary>

Yes. The server may have processed tokens before the client received an error or disconnected.
</details>

## Practical assignment

### 🎯 Build a Fault-Tolerant AI Playground

**File:** `01_basics/32_fault_tolerant_ai_playground.py`

Combine Lessons 1–7: dynamic prompts, configurable roles, temperature/output limits, input token counting, text and structured JSON modes, streaming, bounded retries, logging, estimated budget ($0.05), session dashboard, Markdown/JSON export and graceful cancellation.

```text
1. Generate Text Response
2. Generate Streaming Response
3. Generate Structured JSON
4. Configure AI Settings
5. View Session Dashboard
6. Exit
```

| Test case | Expected result |
|---|---|
| Empty prompt | No API call |
| Missing key | Friendly startup error |
| HTTP 400 / 403 | No retry |
| Temporary 429 / 503 | Bounded retry |
| Persistent 429 | Stop at configured limit |
| Timeout | Bounded retry |
| Invalid JSON | Reject via Pydantic |
| Interrupted stream | Mark incomplete |
| Budget exhausted | Block further estimated spend |
| Ctrl+C | Graceful cancellation |

Use simulated errors or mocks rather than intentionally exhausting your actual quota.

<details><summary>Hint 1 — Reuse the service</summary>

```python
from services.gemini_service import GeminiService

service = GeminiService(max_attempts=4)
try:
    result = service.generate("Explain AI agents")
    print(result.text)
finally:
    service.close()
```
</details>
<details><summary>Hint 2 — Reserve estimated budget for retries</summary>

```python
def can_afford(estimated_cost_per_attempt, max_attempts, remaining_budget):
    estimated_max_cost = estimated_cost_per_attempt * max_attempts
    return estimated_max_cost <= remaining_budget
```

Include system instructions, schema overhead and thinking tokens where applicable. This is an estimate, not a guaranteed billing cap. Account for unknown usage conservatively.
</details>
<details><summary>Hint 3 — Simulate an API failure</summary>

```python
from google.genai import errors

def simulated_failure():
    raise errors.ServerError(503, {"error": {
        "code": 503, "status": "UNAVAILABLE", "message": "Simulated failure"
    }})
```

Use in a mock or separate test; constructor compatibility depends on SDK version.
</details>
<details><summary>Hint 4 — Calculate success rate</summary>

```python
def success_rate(successful, total):
    return successful / total * 100 if total else 0
```
</details>

## Repository structure

```text
ai-agent-development/
├── docs/
│   ├── LESSON-01.md
│   ├── LESSON-02.md
│   ├── LESSON-03.md
│   ├── LESSON-04.md
│   ├── LESSON-05.md
│   ├── LESSON-06.md
│   └── LESSON-07.md
├── 01_basics/
│   ├── ...
│   ├── 25_exception_basics.py
│   ├── 26_gemini_error_handling.py
│   ├── 27_retry_simulation.py
│   ├── 28_sdk_retry_configuration.py
│   ├── 29_structured_error_handling.py
│   ├── 30_stream_error_handling.py
│   ├── 31_resilient_ai_assistant.py
│   └── 32_fault_tolerant_ai_playground.py  # Assignment
├── services/
│   ├── __init__.py
│   └── gemini_service.py
├── logs/
├── reports/
├── responses/
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

```gitignore
.env
.venv/
__pycache__/
*.pyc
logs/
reports/
responses/
ai_response.txt
```

## Learning checklist

- [ ] Understand Python exception handling and custom exceptions.
- [ ] Classify Gemini HTTP errors.
- [ ] Explain RPM, TPM, RPD and throttling.
- [ ] Implement exponential backoff and jitter.
- [ ] Configure SDK retries and timeouts.
- [ ] Validate structured responses.
- [ ] Handle interrupted streaming.
- [ ] Configure safe application logging.
- [ ] Build and test the reusable Gemini service.
- [ ] Complete the fault-tolerant playground assignment.

## References and next steps

- [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting)
- [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)
- [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/)
- [Python exceptions](https://docs.python.org/3/tutorial/errors.html)
- [Python logging](https://docs.python.org/3/library/logging.html)
- [Python dataclasses](https://docs.python.org/3/library/dataclasses.html)
- [HTTPX exceptions](https://www.python-httpx.org/exceptions/)

### 🏁 Phase 2 milestone

All seven fundamentals lessons are covered. Next: **Phase 3 — Conversation History & Memory**, beginning with Lesson 8 — Conversation History & Chat Sessions, followed by persistent memory and context summarization. Later phases introduce function calling, agents from scratch, RAG, LangGraph/MCP and production architecture. Final capstone: AI Content Validation Agent for Contentstack CMS.

> **Key takeaway:** Reliable AI applications classify failures, retry within limits, validate results and protect downstream business operations.
