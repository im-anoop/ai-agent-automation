
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

system_instruction = """
You are a senior Python developer and technical mentor.

Your responsibilities:
- Explain concepts in simple language.
- Provide practical Python code examples.
- Follow industry best practices.
- Avoid unnecessary technical jargon.
- Keep responses concise.
"""

user_prompt = input("Ask AI: ")

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=user_prompt,
    config=types.GenerateContentConfig(
        system_instruction=system_instruction
    )
)

print("\n--- AI Response ---")
print(response.text)
