"""
Quick test to verify OpenAI API key is valid.
"""
import logging
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Load environment variables from parent directory
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("OPENAI_API_KEY")

logger.info("Testing OpenAI API key: %s...%s", api_key[:20], api_key[-4:])

try:
    client = OpenAI(api_key=api_key)

    # Test 1: Embeddings
    logger.info("Test 1: Testing embeddings...")
    response = client.embeddings.create(
        input="Hello, world!",
        model="text-embedding-3-small"
    )
    logger.info("Embeddings work! Dimension: %s", len(response.data[0].embedding))

    # Test 2: Chat completions
    logger.info("Test 2: Testing chat completions...")
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "user", "content": "Say 'Hello!'"}
        ],
        max_tokens=10
    )
    logger.info("Chat completions work! Response: %s", response.choices[0].message.content)

    logger.info("=" * 60)
    logger.info("All tests passed! Your OpenAI API key is valid.")
    logger.info("=" * 60)

except Exception as e:
    logger.exception("Error while validating API key: %s", e)
    logger.warning("Your API key may be invalid, lack credits, or miss required model access.")
    logger.info("Please check:")
    logger.info("  - https://platform.openai.com/api-keys")
    logger.info("  - https://platform.openai.com/usage")
