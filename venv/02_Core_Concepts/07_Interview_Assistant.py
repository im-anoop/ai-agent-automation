
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Define system instructions
SYSTEM_INSTRUCTION = """
# ROLE
You are a senior Sitecore and .NET technical interviewer.

# OBJECTIVE
Help software developers prepare for technical interviews.

# RESPONSIBILITIES
- Generate exactly 5 interview questions.
- Provide accurate and detailed answers.
- Include practical code examples where applicable.
- Categorize questions by difficulty.
- Include real-world development scenarios.

# CONSTRAINTS
- Generate questions relevant to the provided topic.
- Do not repeat questions.
- Do not invent technical information.
- Follow industry best practices.
- Generate 1 Easy, 2 Medium and 2 Hard questions.

# OUTPUT FORMAT

Question Number:
Difficulty: Easy, Medium or Hard
Question:
Answer:
Practical Example:
"""

print("=== AI Technical Interviewer ===")
print("Type 'exit' to close the application.")

while True:

    # Accept dynamic user input
    topic = input("\nEnter interview topic: ").strip()

    # Exit condition
    if topic.lower() == "exit":
        print("Interview preparation completed.")
        break

    # Validate input
    if not topic:
        print("Please enter a valid topic.")
        continue

    # Prepare user prompt
    user_prompt = f"""
    Generate 5 technical interview questions
    with answers for the following topic:

    Topic: {topic}
    """

    # Send request to Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION
        )
    )

    # Display generated response
    print("\n--- Interview Questions ---")
    print(response.text)

    # Display token consumption
    usage = response.usage_metadata

    if usage:
        print("\n--- Token Usage ---")
        print("Input Tokens:", usage.prompt_token_count)
        print("Output Tokens:", usage.candidates_token_count)
        print("Total Tokens:", usage.total_token_count)
