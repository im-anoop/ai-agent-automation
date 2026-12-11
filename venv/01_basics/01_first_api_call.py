import os
from dotenv import load_dotenv
from google import genai

# 1. Load the .env file
load_dotenv()

# 2. Read the API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

# 3. Create Gemini client
client = genai.Client(api_key=api_key)

# 4. Send a prompt to Gemini
response = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="Explain Biology in simple words, with one example."
)

# 5. Display the response
print("\nGemini AI Response:")
print(response.output_text)