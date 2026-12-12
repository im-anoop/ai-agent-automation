import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

# STEP 1: Load credentials and initialize the Gemini client.
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

# STEP 2: Define the model's role and accept a topic.
SYSTEM_INSTRUCTION = "You are a technical learning assistant."
topic = input("Enter a technical topic: ").strip()

# STEP 3: Describe the expected fields in the prompt.
prompt = f"""
Explain this topic: {topic}
Return a JSON object with topic, definition, advantages (string array),
disadvantages (string array), and practical_example.
"""

# STEP 4: Request JSON instead of ordinary text.
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    response_mime_type="application/json"
)

# STEP 5: Send the request and display raw JSON.
response = client.models.generate_content(
    model=MODEL, contents=prompt, config=config
)
print("\n--- Raw JSON ---")
print(response.text)

# STEP 6: Deserialize and access the expected properties.
# This example deliberately has no formal response schema.
try:
    data = json.loads(response.text or "")
    print("Topic:", data["topic"])
    print("Definition:", data["definition"])
    print("Advantages:")
    for advantage in data["advantages"]:
        print("-", advantage)
    print("Disadvantages:")
    for disadvantage in data["disadvantages"]:
        print("-", disadvantage)
    print("Example:", data["practical_example"])
except (json.JSONDecodeError, KeyError, TypeError) as error:
    print("Unexpected response:", error)