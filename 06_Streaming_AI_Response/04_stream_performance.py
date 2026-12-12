
import os
import time

from dotenv import load_dotenv
from google import genai


# ============================================================
# STEP 1: Initialize Gemini API
# ============================================================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


# ============================================================
# STEP 2: Accept user input
# ============================================================

prompt = input("Enter your prompt: ").strip()


# ============================================================
# STEP 3: Initialize performance tracking
# ============================================================

# perf_counter() provides a high-resolution timer
# suitable for measuring elapsed execution time.
start_time = time.perf_counter()

first_text_time = None

chunk_count = 0

response_chunks = []

usage = None


# ============================================================
# STEP 4: Start streaming generation
# ============================================================

response_stream = client.models.generate_content_stream(
    model=MODEL,
    contents=prompt
)

print("\n--- AI Response ---\n")


# ============================================================
# STEP 5: Process streaming chunks
# ============================================================

for chunk in response_stream:

    chunk_count += 1

    if chunk.text:

        # Record the time when the first visible
        # text chunk is received.
        if first_text_time is None:

            first_text_time = time.perf_counter()

        # Display the chunk immediately.
        print(chunk.text, end="", flush=True)

        # Accumulate the response.
        response_chunks.append(chunk.text)

    # Keep the latest available usage metadata.
    # Usage information may arrive in later chunks.
    if chunk.usage_metadata is not None:

        usage = chunk.usage_metadata


# ============================================================
# STEP 6: Calculate performance metrics
# ============================================================

end_time = time.perf_counter()

total_response_time = end_time - start_time

full_response = "".join(response_chunks)


# ============================================================
# STEP 7: Display streaming statistics
# ============================================================

print("\n\n--- Performance Statistics ---")

if first_text_time is not None:

    time_to_first_text = (
        first_text_time - start_time
    )

    print(
        f"Time to First Text: "
        f"{time_to_first_text:.3f} seconds"
    )

else:

    print("No visible text was received.")

print(
    f"Total Response Time: "
    f"{total_response_time:.3f} seconds"
)

print("Total Chunks:", chunk_count)

print("Total Characters:", len(full_response))


# ============================================================
# STEP 8: Display token consumption
# ============================================================

if usage:

    input_tokens = usage.prompt_token_count or 0

    output_tokens = usage.candidates_token_count or 0

    thinking_tokens = usage.thoughts_token_count or 0

    total_tokens = usage.total_token_count or 0

    print("\n--- Token Usage ---")

    print("Input Tokens:", input_tokens)
    print("Output Tokens:", output_tokens)
    print("Thinking Tokens:", thinking_tokens)
    print("Total Tokens:", total_tokens)

    # Calculate end-to-end output token throughput.
    # This includes request latency and other overhead.
    if total_response_time > 0:

        tokens_per_second = (
            output_tokens / total_response_time
        )

        print(
            f"Effective Output Throughput: "
            f"{tokens_per_second:.2f} tokens/sec"
        )
