
import os
import time

from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ============================================================
# STEP 1: Initialize Gemini API
# ============================================================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


# ============================================================
# STEP 2: Define application configuration
# ============================================================

SYSTEM_INSTRUCTION = """
You are a senior software development instructor.

Explain technical concepts clearly.
Provide practical examples when appropriate.
Use well-structured Markdown formatting.
Avoid unnecessary explanations.
"""

MAX_OUTPUT_TOKENS = 2048

# Illustrative pricing per million tokens.
# Replace with the actual applicable model pricing.
INPUT_PRICE = 0.25

OUTPUT_PRICE = 1.50


# ============================================================
# STEP 3: Initialize session statistics
# ============================================================

session = {
    "requests": 0,
    "streaming_requests": 0,
    "normal_requests": 0,
    "total_tokens": 0,
    "total_cost": 0.0,
    "total_time": 0.0
}


# ============================================================
# STEP 4: Create reusable generation configuration
# ============================================================

def get_config():

    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=1.0,
        max_output_tokens=MAX_OUTPUT_TOKENS
    )


# ============================================================
# STEP 5: Implement streaming generation
# ============================================================

def generate_streaming(prompt):

    # Initialize request-level tracking variables.
    start_time = time.perf_counter()

    first_text_time = None

    response_chunks = []

    chunk_count = 0

    usage = None

    # Create a streaming API request.
    response_stream = client.models.generate_content_stream(
        model=MODEL,
        contents=prompt,
        config=get_config()
    )

    print("\n--- Streaming AI Response ---\n")

    # Process each incoming response object.
    for chunk in response_stream:

        chunk_count += 1

        if chunk.text:

            # Capture the time to first visible text.
            if first_text_time is None:

                first_text_time = time.perf_counter()

            # Display the current text immediately.
            print(
                chunk.text,
                end="",
                flush=True
            )

            # Store text for later processing.
            response_chunks.append(chunk.text)

        # Retain the latest available usage metadata.
        if chunk.usage_metadata is not None:

            usage = chunk.usage_metadata

    # Record the completion time.
    end_time = time.perf_counter()

    print()

    # Reconstruct the complete response.
    full_response = "".join(response_chunks)

    # Calculate first visible text latency.
    first_text_latency = None

    if first_text_time is not None:

        first_text_latency = (
            first_text_time - start_time
        )

    # Return a standardized result dictionary.
    return {
        "text": full_response,
        "usage": usage,
        "chunks": chunk_count,
        "first_text_time": first_text_latency,
        "total_time": end_time - start_time,
        "mode": "streaming"
    }


# ============================================================
# STEP 6: Implement non-streaming generation
# ============================================================

def generate_normal(prompt):

    start_time = time.perf_counter()

    # Wait for the complete API response.
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=get_config()
    )

    end_time = time.perf_counter()

    full_response = response.text or ""

    print("\n--- AI Response ---\n")

    print(full_response)

    # Return the same result structure used by
    # the streaming generation function.
    return {
        "text": full_response,
        "usage": response.usage_metadata,
        "chunks": None,
        "first_text_time": None,
        "total_time": end_time - start_time,
        "mode": "normal"
    }


# ============================================================
# STEP 7: Calculate estimated API cost
# ============================================================

def calculate_cost(usage):

    # Missing metadata means cost cannot be estimated.
    if usage is None:

        return None

    input_tokens = usage.prompt_token_count or 0

    output_tokens = usage.candidates_token_count or 0

    thinking_tokens = usage.thoughts_token_count or 0

    input_cost = (
        input_tokens / 1_000_000
    ) * INPUT_PRICE

    # Include thinking tokens in this simplified
    # output pricing calculation.
    output_cost = (
        (output_tokens + thinking_tokens)
        / 1_000_000
    ) * OUTPUT_PRICE

    return input_cost + output_cost


# ============================================================
# STEP 8: Display request performance metrics
# ============================================================

def display_statistics(result):

    print("\n--- Request Statistics ---")

    print("Response Mode:", result["mode"])

    print(
        f"Total Response Time: "
        f"{result['total_time']:.3f} seconds"
    )

    # First-text timing is available only when
    # visible text was received through streaming.
    if result["first_text_time"] is not None:

        print(
            f"Time to First Text: "
            f"{result['first_text_time']:.3f} seconds"
        )

    if result["chunks"] is not None:

        print("Chunks Received:", result["chunks"])

    print(
        "Response Characters:",
        len(result["text"])
    )

    usage = result["usage"]

    if usage is not None:

        print("\n--- Token Usage ---")

        print(
            "Input Tokens:",
            usage.prompt_token_count or 0
        )

        print(
            "Output Tokens:",
            usage.candidates_token_count or 0
        )

        print(
            "Thinking Tokens:",
            usage.thoughts_token_count or 0
        )

        print(
            "Total Tokens:",
            usage.total_token_count or 0
        )

    cost = calculate_cost(usage)

    if cost is not None:

        print(f"Estimated API Cost: ${cost:.6f}")

    else:

        print("Estimated API Cost: Unavailable")


# ============================================================
# STEP 9: Update cumulative session statistics
# ============================================================

def update_session(result):

    session["requests"] += 1

    session["total_time"] += result["total_time"]

    if result["mode"] == "streaming":

        session["streaming_requests"] += 1

    else:

        session["normal_requests"] += 1

    usage = result["usage"]

    if usage is not None:

        session["total_tokens"] += (
            usage.total_token_count or 0
        )

        cost = calculate_cost(usage)

        if cost is not None:

            session["total_cost"] += cost


# ============================================================
# STEP 10: Save response as a Markdown document
# ============================================================

def save_response(prompt, result):

    # Create the output directory if it does not exist.
    directory = Path("responses")

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate a unique timestamp-based filename.
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    file_path = directory / f"response_{timestamp}.md"

    # Prepare the Markdown document.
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

    # Write the Markdown content to the file.
    file_path.write_text(
        markdown_content,
        encoding="utf-8"
    )

    return file_path


# ============================================================
# STEP 11: Display cumulative session report
# ============================================================

def display_session():

    print("\n=== Session Dashboard ===")

    print("Total Requests:", session["requests"])

    print(
        "Streaming Requests:",
        session["streaming_requests"]
    )

    print(
        "Non-Streaming Requests:",
        session["normal_requests"]
    )

    print(
        "Recorded Total Tokens:",
        session["total_tokens"]
    )

    print(
        f"Recorded Estimated Cost: "
        f"${session['total_cost']:.6f}"
    )

    # Prevent division by zero.
    if session["requests"] > 0:

        average_time = (
            session["total_time"]
            / session["requests"]
        )

        print(
            f"Average Response Time: "
            f"{average_time:.3f} seconds"
        )


# ============================================================
# STEP 12: Start the main application
# ============================================================

print("=== Real-Time AI Technical Assistant ===")

while True:

    print("\nSelect response mode:")

    print("1. Streaming Response")
    print("2. Non-Streaming Response")
    print("3. View Session Statistics")
    print("4. Exit")

    choice = input("\nEnter your choice: ").strip()


    # STEP 13: Handle application menu actions.

    if choice == "4":

        display_session()

        print("\nApplication closed.")

        break

    if choice == "3":

        display_session()

        continue

    if choice not in ["1", "2"]:

        print("Invalid selection.")

        continue


    # STEP 14: Accept the user prompt.

    prompt = input("\nEnter your prompt: ").strip()

    if not prompt:

        print("Prompt cannot be empty.")

        continue


    # STEP 15: Execute the selected generation mode.

    try:

        if choice == "1":

            result = generate_streaming(prompt)

        else:

            result = generate_normal(prompt)


    except KeyboardInterrupt:

        # Allow the user to interrupt a generation.
        # Partial responses are not saved or counted
        # as completed requests in this example.
        print("\n\nGeneration interrupted.")

        continue


    # STEP 16: Process the completed response.

    display_statistics(result)

    update_session(result)


    # STEP 17: Optionally save the generated response.

    save_choice = input(
        "\nSave response as Markdown? (y/n): "
    ).strip().lower()

    if save_choice == "y":

        file_path = save_response(
            prompt,
            result
        )

        print("Response saved to:", file_path)
