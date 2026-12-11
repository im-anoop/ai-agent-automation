import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

while True:

    user_prompt = input("\nAsk AI: ")

    if user_prompt.lower().strip() == "exit":
        print("Goodbye!")
        break

    if not user_prompt.strip():
        continue

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt
    )

    print("\nAI:", response.text)

    usage = response.usage_metadata

    if usage:
        print("\nInput Tokens:", usage.prompt_token_count)
        print("Output Tokens:", usage.candidates_token_count)
        print("Total Tokens:", usage.total_token_count)