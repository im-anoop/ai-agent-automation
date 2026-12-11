import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="What is an AI agent? Explain in 50 words."
)

print(response.text)
print(response.model_dump_json(indent=2))

print("\n--- AI Response ---")
print(response.text)

print("\n--- Model Information ---")
print("Model:", response.model_version)

if response.candidates:
    print("Role:", response.candidates[0].content.role)
    print("Finish Reason:", response.candidates[0].finish_reason)

print("\n--- Token Usage ---")

usage = response.usage_metadata

if usage:
    print("Input Tokens:", usage.prompt_token_count)
    print("Output Tokens:", usage.candidates_token_count)
    print("Total Tokens:", usage.total_token_count)
