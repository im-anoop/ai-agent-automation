
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Accept dynamic user input
user_prompt = input("Ask AI: ")

# Send request to Gemini api
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=user_prompt
)

# Display AI response
print("\n--- AI Response ---")
print(response.text)

# Display model information
print("\n--- Model Information ---")
print("Model:", response.model_version)

if response.candidates:
    print("Role:", response.candidates[0].content.role)
    print("Finish Reason:", response.candidates[0].finish_reason)

# Display token usage
print("\n--- Token Usage ---")

usage = response.usage_metadata

if usage:
    print("Input Tokens:", usage.prompt_token_count)
    print("Output Tokens:", usage.candidates_token_count)
    print("Total Tokens:", usage.total_token_count)
