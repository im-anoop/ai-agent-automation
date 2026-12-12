
# ============================================================
# STEP 1: Import required libraries
# ============================================================

# Used to access environment variables such as the API key
import os

# Used to load environment variables from the .env file
from dotenv import load_dotenv

# Google Gen AI SDK for communicating with the Gemini API
from google import genai

# Provides configuration classes and data types for Gemini
from google.genai import types


# ============================================================
# STEP 2: Load environment variables
# ============================================================

# Load all environment variables defined in the .env file
load_dotenv()


# ============================================================
# STEP 3: Initialize the Gemini client
# ============================================================

# Create a Gemini client using the API key from the .env file.
# This client is responsible for communicating with Gemini.
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# ============================================================
# STEP 4: Define the AI model and system instructions
# ============================================================

# Define the LLM that will process our requests.
# Using a constant avoids repeating the model name.
MODEL = "gemini-3.5-flash-lite"

# System instructions define the role, behaviour and
# responsibilities of the AI model.
SYSTEM_INSTRUCTION = """
You are a helpful AI technical assistant.
Provide accurate and well-structured responses.
"""


# ============================================================
# STEP 5: Display application welcome message
# ============================================================

print("=== AI Generation Playground ===")
print("Type 'exit' to close the application.")


# ============================================================
# STEP 6: Start the continuous application loop
# ============================================================

# The while loop keeps the application running until
# the user explicitly enters 'exit'.
while True:

    # Accept a dynamic prompt from the user.
    # strip() removes leading and trailing whitespace.
    prompt = input("\nEnter your prompt: ").strip()

    # Check whether the user wants to close the application.
    # lower() makes the comparison case-insensitive.
    if prompt.lower() == "exit":
        print("Application closed.")

        # break terminates the while loop.
        break

    # Prevent empty prompts from being sent to the API.
    if not prompt:

        # continue skips the remaining code and starts
        # the next iteration of the while loop.
        continue


    # ========================================================
    # STEP 7: Accept dynamic generation configuration
    # ========================================================

    # The try block handles invalid numeric inputs.
    # For example, entering 'abc' instead of a number
    # would otherwise cause a ValueError.
    try:

        # Temperature controls randomness in token selection.
        # Lower values generally produce more focused responses.
        # Higher values generally produce more varied responses.
        #
        # float() converts the string input into a decimal number.
        # If the user presses Enter, the default value is 1.0.
        temperature = float(
            input("Temperature (0-2) [1.0]: ") or "1.0"
        )

        # Top P controls token selection based on cumulative
        # probability (also known as nucleus sampling).
        #
        # If the user presses Enter, the default value is 0.95.
        top_p = float(
            input("Top P (0-1) [0.95]: ") or "0.95"
        )

        # Maximum output tokens limits the generation budget.
        # It is measured in tokens, not words or characters.
        #
        # int() converts the input into an integer.
        # If the user presses Enter, the default is 2048.
        max_tokens = int(
            input("Max output tokens [2048]: ") or "2048"
        )

    # Catch errors caused by invalid numeric input.
    except ValueError:
        print("Please enter valid numeric values.")

        # Return to the beginning of the application loop.
        continue


    # ========================================================
    # STEP 8: Validate generation configuration
    # ========================================================

    # Ensure temperature is within our application's
    # allowed range of 0 to 2.
    if not 0 <= temperature <= 2:
        print("Invalid temperature.")
        continue

    # Ensure Top P is greater than 0 and less than
    # or equal to 1.
    if not 0 < top_p <= 1:
        print("Invalid Top P.")
        continue

    # Ensure the maximum output token limit is positive.
    if max_tokens <= 0:
        print("Invalid token limit.")
        continue


    # ========================================================
    # STEP 9: Prepare the generation configuration object
    # ========================================================

    # GenerateContentConfig is an SDK-provided class used
    # to configure how Gemini generates its response.
    #
    # Here we combine the system instruction with the
    # generation parameters provided by the user.
    generation_config = types.GenerateContentConfig(

        # Defines the behaviour and role of the AI model.
        system_instruction=SYSTEM_INSTRUCTION,

        # Controls randomness during token selection.
        temperature=temperature,

        # Restricts token selection by cumulative probability.
        top_p=top_p,

        # Sets the maximum generation token budget.
        max_output_tokens=max_tokens
    )


    # ========================================================
    # STEP 10: Send the API request to Gemini
    # ========================================================

    # generate_content() sends a request to the Gemini API.
    #
    # The request contains:
    # 1. Model identifier
    # 2. User prompt
    # 3. System instructions and generation configuration
    #
    # The API processes the request and returns a response
    # object containing generated content and metadata.
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=generation_config
    )


    # ========================================================
    # STEP 11: Display the generation configuration
    # ========================================================

    # Display the configuration submitted to Gemini.
    # This helps us compare responses generated using
    # different parameter values.
    print("\n--- Generation Configuration ---")
    print("Temperature:", temperature)
    print("Top P:", top_p)
    print("Max Output Tokens:", max_tokens)


    # ========================================================
    # STEP 12: Display the generated AI response
    # ========================================================

    print("\n--- AI Response ---")

    # response.text is a convenience property provided
    # by the SDK to access generated text.
    print(response.text)


    # ========================================================
    # STEP 13: Check the generation finish reason
    # ========================================================

    # candidates contains the responses generated by Gemini.
    # Check whether candidates exist before accessing them.
    if response.candidates:

        # Access the first candidate using index [0].
        #
        # finish_reason indicates why generation stopped.
        #
        # Common reasons:
        # STOP       - Natural completion or stop sequence
        # MAX_TOKENS - Generation token limit reached
        # SAFETY     - Generation stopped for safety reasons
        print(
            "\nFinish Reason:",
            response.candidates[0].finish_reason
        )


    # ========================================================
    # STEP 14: Extract token usage metadata
    # ========================================================

    # usage_metadata contains information about the number
    # of tokens consumed during the API request.
    #
    # This is useful for monitoring API usage,
    # performance and potential costs.
    usage = response.usage_metadata


    # ========================================================
    # STEP 15: Display token consumption
    # ========================================================

    # Check whether token usage metadata is available.
    if usage:

        print("\n--- Token Usage ---")

        # Number of tokens consumed by the input prompt,
        # system instructions and other input context.
        print("Input Tokens:", usage.prompt_token_count)

        # Number of tokens in the generated candidates.
        print("Output Tokens:", usage.candidates_token_count)

        # Total tokens consumed by the request.
        # May also include thinking or other token categories.
        print("Total Tokens:", usage.total_token_count)


    # ========================================================
    # STEP 16: Repeat the application flow
    # ========================================================

    # After displaying the response and token usage,
    # execution returns to the beginning of the while loop.
    #
    # The user can enter another prompt with a different
    # generation configuration or type 'exit' to terminate.
