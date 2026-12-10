"""Cloud vision model (Gemini API) as a defect classifier: same question as the open VLMs, JSON answer.

The model runs on Google's servers; only the image and the question are sent. Gemini 3 and newer models do not
return token probabilities (logprobs), so the score of an image is the defect probability the model writes in its
answer (0 to 100, divided by 100). Every response is saved to a cache folder, so a run that stops on the daily
limit of the free tier goes on from the next image when it is started again.
"""

import json
import os
import time

import pandas as pd
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

CLOUD_PROMPT = ("This is a photo of a printed circuit board from a factory inspection camera. "
                "Does the board have any defect, such as a bent or missing pin, a scratch, or melted solder? "
                "Answer in JSON: defect (true or false), defect_probability (0 to 100, how likely it is that the "
                "board has a defect) and reason (one short sentence on what you see).")


class BoardAnswer(BaseModel):
    """The JSON the model must return (structured output, checked by the API)."""
    defect: bool = Field(description="true if the board has any defect")
    defect_probability: int = Field(description="how likely it is that the board has a defect, 0 to 100")
    reason: str = Field(description="one short sentence on what you see")


def make_client():
    """Gemini client. The API key is read from the GEMINI_API_KEY environment variable, never from the notebook."""
    assert os.environ.get("GEMINI_API_KEY"), "Set the GEMINI_API_KEY environment variable first"
    return genai.Client()


def ask_gemini(client, image_path, cfg, prompt=CLOUD_PROMPT):
    """Send one image and the prompt, return the raw answer, token counts and the time of the request."""
    with open(image_path, "rb") as f:
        image = types.Part.from_bytes(data=f.read(), mime_type="image/jpeg")
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=BoardAnswer,
        thinking_config=types.ThinkingConfig(thinking_level=cfg["thinking_level"]),
        media_resolution=cfg["media_resolution"])
    start = time.perf_counter()
    response = client.models.generate_content(model=cfg["model"], contents=[image, prompt], config=config)
    latency_ms = 1000 * (time.perf_counter() - start)
    usage = response.usage_metadata
    return {"text": response.text, "model_version": response.model_version, "latency_ms": latency_ms,
            "tokens_in": usage.prompt_token_count, "tokens_out": usage.candidates_token_count or 0,
            "tokens_thinking": usage.thoughts_token_count or 0}
