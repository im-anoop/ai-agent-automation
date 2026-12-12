
import os
from dotenv import load_dotenv
from google import genai


# STEP 1: Initialize Gemini client
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


# STEP 2: Accept user input
prompt = input("Enter your prompt: ").strip()


# STEP 3: Initialize response storage
# Store individual text chunks in a Python list.
response_chunks = []

chunk_count = 0


# STEP 4: Create streaming request
response_stream = client.models.generate_content_stream(
    model=MODEL,
    contents=prompt
)


# STEP 5: Process and store chunks
print("\n--- AI Response ---\n")

for chunk in response_stream:

    # Count all received response objects.
    chunk_count += 1

    if chunk.text:

        # Display the current chunk immediately.
        print(chunk.text, end="", flush=True)

        # Store the current text for later processing.
        response_chunks.append(chunk.text)


# STEP 6: Combine all text chunks
# join() concatenates the strings without inserting
# additional characters between them.
full_response = "".join(response_chunks)


# STEP 7: Display response statistics
print("\n\n--- Streaming Statistics ---")

print("Total Chunks:", chunk_count)
print("Characters:", len(full_response))
print("Words:", len(full_response.split()))


# STEP 8: Save the complete response
with open(
    "ai_response.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(full_response)

print("\nResponse saved to ai_response.txt")
