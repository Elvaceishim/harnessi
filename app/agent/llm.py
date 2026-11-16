
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    default_headers={
        "HTTP-Referer": "https://github.com/Elvaceishim/harnessi",
        "X-Title": "Harnessi",
    },
)

MODEL = os.getenv("OPENROUTER_MODEL")


def generate_response(task: str) -> str:
    """Send a task to the LLM and return its response."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": task,
            }
        ],
    )

    return response.choices[0].message.content or ""


def generate_completion(messages: list, tools: list | None = None):
    """Send messages to the LLM, optionally providing available tools."""

    request = {
        "model": MODEL,
        "messages": messages,
    }

    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"

    response = client.chat.completions.create(**request)

    return response.choices[0].message
