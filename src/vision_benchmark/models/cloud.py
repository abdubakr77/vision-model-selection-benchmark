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


def run_split(client, items, cache_dir, cfg, log_every=10):
    """Ask the model about every (image_id, image_path) in items, one request at a time.

    Images already in cache_dir are skipped, so the loop goes on where it stopped. Requests are spaced to stay under
    cfg["rpm"] requests per minute. On a rate limit error (429) the loop waits a minute and tries again; a second
    429 in a row means the daily limit is reached, so the loop stops and says how many images are left. A server
    error (5xx, for example 503 "high demand") is tried again after busy_waits seconds (longer each time); if the
    servers are still busy after the last wait, the loop stops the same way. Any other error (a wrong setting or
    key) is raised as it is. Returns the number of images still missing from the cache.
    """
    os.makedirs(cache_dir, exist_ok=True)
    todo = [(i, p) for i, p in items if not os.path.exists(os.path.join(cache_dir, f"{i}.json"))]
    print(f"{len(items) - len(todo)} of {len(items)} images already cached, {len(todo)} to ask")
    gap_s = 60 / cfg["rpm"]
    busy_waits = (30, 60, 120, 240, 480)
    last = 0.0
    for n, (image_id, path) in enumerate(todo, 1):
        rate_hits = server_hits = 0
        while True:
            time.sleep(max(0.0, gap_s - (time.perf_counter() - last)))
            last = time.perf_counter()
            try:
                answer = ask_gemini(client, path, cfg)
                break
            except errors.APIError as e:
                left = len(todo) - n + 1
                if e.code == 429 and rate_hits == 0:
                    rate_hits += 1
                    print(f"rate limit at image {n}, waiting 60 s")
                    time.sleep(60)
                elif e.code == 429:
                    print(f"stopped: daily limit reached ({e.message}). {left} images left; run this cell again "
                          "later (the free tier limit resets at midnight Pacific time)")
                    return left
                elif e.code >= 500 and server_hits < len(busy_waits):
                    print(f"Google's servers are busy (error {e.code}) at image {n}, "
                          f"waiting {busy_waits[server_hits]} s")
                    time.sleep(busy_waits[server_hits])
                    server_hits += 1
                elif e.code >= 500:
                    print(f"stopped: Google's servers still busy after {sum(busy_waits) // 60} minutes "
                          f"({e.message}). {left} images left; run this cell again later")
                    return left
                else:
                    raise
        with open(os.path.join(cache_dir, f"{image_id}.json"), "w", encoding="utf-8") as f:
            json.dump({"image_id": image_id, **answer}, f)
        if n % log_every == 0 or n == len(todo):
            print(f"{n}/{len(todo)} | last answer {answer['latency_ms']:.0f} ms | "
                  f"tokens in {answer['tokens_in']}, out {answer['tokens_out']}, thinking {answer['tokens_thinking']}")
    return 0


def read_cache(cache_dir, df):
    """Predictions table from the cached answers: df (one split of split.csv) plus score, answer, reason,
    parse_ok, latency and tokens. score = defect_probability / 100. An answer that does not parse gets score 0.5
    and parse_ok False, so it is counted and reported instead of dropped."""
    rows = []
    for image_id in df["image_id"]:
        with open(os.path.join(cache_dir, f"{image_id}.json"), encoding="utf-8") as f:
            c = json.load(f)
        try:
            a = BoardAnswer.model_validate_json(c["text"])
            parsed = {"score": min(max(a.defect_probability, 0), 100) / 100, "answer": "yes" if a.defect else "no",
                      "reason": a.reason, "parse_ok": True}
        except ValueError:
            parsed = {"score": 0.5, "answer": "", "reason": "", "parse_ok": False}
        rows.append({"image_id": image_id, **parsed, "raw_output": c["text"], "latency_ms": c["latency_ms"],
                     "tokens_in": c["tokens_in"], "tokens_out": c["tokens_out"] + c["tokens_thinking"],
                     "model_version": c["model_version"]})
    cols = ["image_id", "label", "defect_type", "has_small_box"]
    return df[cols].merge(pd.DataFrame(rows), on="image_id")
