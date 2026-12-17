"""Structured requests for the two captioning stages."""

import base64
import json
import logging
from io import BytesIO


class CaptionAPIError(RuntimeError):
    """A request failure with a message safe to show at the CLI."""


def make_client():
    import openai

    # SDK debug logging can contain request bodies. Keep it off for this command.
    for name in ("openai", "httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    try:
        return openai.OpenAI(base_url="https://api.openai.com/v1", max_retries=2, timeout=900)
    except openai.OpenAIError:
        raise CaptionAPIError("Could not initialize the API client. Set OPENAI_API_KEY in your environment.") from None


def request(client, *, model, stage, instructions, text, schema, max_output_tokens, images=()):
    import openai

    content = [{"type": "input_text", "text": text}]
    for label, image in images:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        jpeg = base64.b64encode(buffer.getvalue()).decode("ascii")
        content.extend([
            {"type": "input_text", "text": f"{label} image:"},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{jpeg}", "detail": "high"},
        ])
    try:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=[{"role": "user", "content": content}],
            store=False,
            reasoning={"effort": "medium"},
            max_output_tokens=max_output_tokens,
            text={"format": {"type": "json_schema", "name": stage, "schema": schema, "strict": True}},
        )
    except openai.APIStatusError as error:
        raise CaptionAPIError(f"{stage} request failed with HTTP {error.status_code}.") from None
    except openai.OpenAIError as error:
        raise CaptionAPIError(f"{stage} request failed ({type(error).__name__}).") from None

    if response.status != "completed":
        return None
    try:
        return json.loads(response.output_text)
    except (json.JSONDecodeError, TypeError):
        return None
