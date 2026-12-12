
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError


# ============================================================
# STEP 1: Initialize Gemini API
# ============================================================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


# ============================================================
# STEP 2: Define the structured response model
# ============================================================

class TechnicalTopic(BaseModel):

    topic: str

    definition: str

    advantages: list[str]

    disadvantages: list[str]

    practical_example: str


# ============================================================
# STEP 3: Accept dynamic input
# ============================================================

topic = input("Enter technical topic: ").strip()


# ============================================================
# STEP 4: Configure structured output
# ============================================================

config = types.GenerateContentConfig(
    system_instruction="""
    You are a senior software development instructor.
    Provide accurate technical explanations.
    """,
    response_mime_type="application/json",
    response_schema=TechnicalTopic,
    max_output_tokens=4096
)


# ============================================================
# STEP 5: Create the streaming request
# ============================================================

response_stream = client.models.generate_content_stream(
    model=MODEL,
    contents=f"Explain the technical topic: {topic}",
    config=config
)


# ============================================================
# STEP 6: Accumulate incoming JSON chunks
# ============================================================

response_chunks = []

print("\n--- Streaming JSON ---\n")

for chunk in response_stream:

    if chunk.text:

        # Display raw JSON as it arrives.
        print(chunk.text, end="", flush=True)

        # Store each partial JSON string.
        response_chunks.append(chunk.text)


# ============================================================
# STEP 7: Reconstruct the complete JSON response
# ============================================================

full_response = "".join(response_chunks)


# ============================================================
# STEP 8: Validate the complete JSON
# ============================================================

try:

    result = TechnicalTopic.model_validate_json(
        full_response
    )

    # STEP 9: Process the validated Python object.
    print("\n\n--- Validated Technical Report ---")

    print("Topic:", result.topic)

    print("Definition:", result.definition)

    print("\nAdvantages:")

    for advantage in result.advantages:

        print("-", advantage)

    print("\nDisadvantages:")

    for disadvantage in result.disadvantages:

        print("-", disadvantage)

    print("\nPractical Example:")

    print(result.practical_example)


except ValidationError as error:

    # Handle incomplete JSON or invalid field values.
    print("\n\nStructured response validation failed.")

    print(error)
