
import os
from dotenv import load_dotenv
from google import genai


# ============================================================
# STEP 1: Load environment variables
# ============================================================

load_dotenv()


# ============================================================
# STEP 2: Initialize Gemini client
# ============================================================

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


# ============================================================
# STEP 3: Accept dynamic user input
# ============================================================

prompt = input("Enter your prompt: ").strip()


# ============================================================
# STEP 4: Create a streaming API request
# ============================================================

# Unlike generate_content(), this method returns
# an iterable sequence of response chunks.

response_stream = client.models.generate_content_stream(
    model=MODEL,
    contents=prompt
)


# ============================================================
# STEP 5: Process incoming response chunks
# ============================================================

print("\n--- AI Response ---\n")

for chunk in response_stream:

    # Some chunks may contain metadata without text.
    # Check whether visible text is available.
    if chunk.text:

        # end="" prevents Python from adding a newline
        # after every response chunk.
        #
        # flush=True immediately writes the output
        # to the terminal instead of buffering it.

        print(
            chunk.text,
            end="",
            flush=True
        )


# ============================================================
# STEP 6: Finish the response
# ============================================================

# Move the terminal cursor to the next line.
print()

print("\n--- Response Completed ---")
