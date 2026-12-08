"""Ask a locally served LLM (Ollama) for the metadata of a research paper.

The LLM is called through Ollama's OpenAI-compatible API, so we can use the
official `openai` Python package with a local base URL.
"""

import json
import os
from typing import cast

from openai import OpenAI

# --- Configuration (can be changed with environment variables) -------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")

SYSTEM_PROMPT = f"""You are explaining a machine learning model's prediction
to someone without a technical background.
The model predicts whether an individual earns more than $50K.
Explain the following SHAP explanation in plain language.
Distinguish between features that increase and decrease
the prediction.
Do not claim that features cause higher income.
Do not invent information that is not present in the data.
The SHAP values are in raw model-output units, not probabilities."""


def ask_llm(explanation_json: str) -> str:
    """Send the paper to the local LLM and return its raw text answer."""
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")  # key is ignored by Ollama
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": explanation_json},
        ],
        response_format={"type": "text"},  # JSON mode
        temperature=0.2,  # low temperature = more stable answers
    )
    return cast(str, response.choices[0].message.content)