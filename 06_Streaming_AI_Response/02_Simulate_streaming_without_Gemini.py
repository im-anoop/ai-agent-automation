
import time


# ============================================================
# STEP 1: Define a generator function
# ============================================================

def generate_text():

    # Simulated AI response chunks.
    chunks = [
        "Welcome ",
        "to ",
        "AI ",
        "Agent ",
        "Development."
    ]

    # Iterate through each chunk.
    for chunk in chunks:

        # Simulate network or generation delay.
        time.sleep(0.5)

        # Return one chunk and pause execution.
        yield chunk


# ============================================================
# STEP 2: Create the generator
# ============================================================

response_stream = generate_text()


# ============================================================
# STEP 3: Consume the generated chunks
# ============================================================

print("Simulated AI Response:\n")

for chunk in response_stream:

    print(
        chunk,
        end="",
        flush=True
    )


# ============================================================
# STEP 4: Complete the response
# ============================================================

print("\n\nStreaming completed.")
