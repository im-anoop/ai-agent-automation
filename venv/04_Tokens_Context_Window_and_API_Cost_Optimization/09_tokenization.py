
import os
from dotenv import load_dotenv
from google import genai

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# STEP 3: Define the AI model
MODEL = "gemini-3.5-flash-lite"

# STEP 4: Accept dynamic user input
prompt = input("Enter your prompt: ").strip()

# STEP 5: Count tokens before generating a response
# This calls the token counting endpoint instead of
# generating an AI response.
token_response = client.models.count_tokens(
    model=MODEL,
    contents=prompt
)

# STEP 6: Display input statistics
print("\n--- Input Statistics ---")
print("Characters:", len(prompt))
print("Words:", len(prompt.split()))
print("Tokens:", token_response.total_tokens)

# STEP 7: Generate the AI response
response = client.models.generate_content(
    model=MODEL,
    contents=prompt
)

# STEP 8: Display generated content
print("\n--- AI Response ---")
print(response.text)

# STEP 9: Extract actual token consumption
usage = response.usage_metadata

# STEP 10: Display token usage
if usage:
    print("\n--- Actual Token Usage ---")
    print("Input Tokens:", usage.prompt_token_count)
    print("Output Tokens:", usage.candidates_token_count)
    print("Thinking Tokens:", usage.thoughts_token_count or 0)
    print("Cached Tokens:", usage.cached_content_token_count or 0)
    print("Total Tokens:", usage.total_token_count)
