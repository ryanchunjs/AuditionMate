from dotenv import load_dotenv
load_dotenv()

"""
llm_client.py
Sends a prompt to the Claude API and returns the generated feedback.

Setup:
    1. Get your API key from https://console.anthropic.com/
    2. Set it as an environment variable:
          export ANTHROPIC_API_KEY="sk-ant-..."
       Or create a .env file in the project root (never commit this to git).
"""

import os
import anthropic
from feedback.prompt_builder import SYSTEM_PROMPT


def get_feedback(user_prompt: str, model: str = "claude-sonnet-4-6") -> str:
    """
    Send the analysis prompt to Claude and return the feedback as a string.

    Args:
        user_prompt: built by prompt_builder.build_prompt()
        model: Claude model to use (claude-sonnet-4-6 is a good balance of
               quality and cost for this use case)

    Returns:
        Feedback text from Claude
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable not set. "
            "See llm_client.py for setup instructions."
        )

    client = anthropic.Anthropic(api_key=api_key)

    message = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": user_prompt}
        ],
    )

    return message.content[0].text
