import os

from openai import AzureOpenAI
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()
import re
import json
import logging
import openai

from cache import redis_client
from cache.config import settings as cache_settings
from guardrails import content_filter
from observability.tracing import prompt_version, record_llm_response, span

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = "You are an expert financial analyst."


def get_openai_client() -> AzureOpenAI:
    """
    Create Azure OpenAI client.

    Returns:
        Azure OpenAI client.
    """
    return AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
    )


# ---------------------------------------------------------------------------
# Layer 2: prompt cache.
#
# Azure OpenAI caches prompt prefixes automatically once a prompt is 1,024
# tokens or longer; cached input tokens are billed at a discount and are
# faster. The cache only matches an identical *prefix*, so every prompt here
# is ordered: static system instructions first, then the (usually large)
# retrieved context, then the part that changes per request (the question).
# We read `usage.prompt_tokens_details.cached_tokens` to report the hit rate.
# ---------------------------------------------------------------------------

def _prompt_cache_kwargs() -> dict:
    """Optional routing hint so requests sharing a prefix reach the same cache."""
    if cache_settings.prompt_cache_key:
        return {"prompt_cache_key": cache_settings.prompt_cache_key}
    return {}


def _llm_span(operation: str, model: str | None, system_prompt: str):
    """One span per Azure OpenAI call (OpenTelemetry GenAI conventions)."""
    return span(
        f"{operation} {model}",
        **{
            "gen_ai.operation.name": operation,
            "gen_ai.provider.name": "azure.ai.openai",
            "gen_ai.request.model": model,
            "invint.prompt.version": prompt_version(system_prompt),
        },
    )


def _record_prompt_cache_usage(response) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    details = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    prompt_tokens = usage.prompt_tokens or 0
    redis_client.record("prompt", "prompt_tokens", prompt_tokens)
    redis_client.record("prompt", "cached_tokens", cached)
    logger.info("LLM prompt tokens=%s cached=%s", prompt_tokens, cached)


def get_chat_completion(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None
) -> str:
    """
    Plain chat completion with a cache-friendly message order.

    Args:
        system_prompt: Static instructions (identical across requests).
        user_prompt: Context followed by the question.
        model: Azure OpenAI deployment name.

    Returns:
        The answer text.
    """
    model = model or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
    with _llm_span("chat", model, system_prompt):
        try:
            response = get_openai_client().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                **_prompt_cache_kwargs()
            )
        except openai.BadRequestError as exc:
            # Layer 7: the deployment guardrail blocked the prompt.
            if content_filter.is_content_filter_error(exc):
                raise content_filter.from_prompt_error(exc) from exc
            raise
        _record_prompt_cache_usage(response)
        record_llm_response(response, "chat", model)
        content_filter.check_response(response)
        return response.choices[0].message.content


def get_structured_completion(
    prompt: str,
    response_model: type[BaseModel],
    model: str | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
) -> BaseModel:
    """
    Generate structured output.

    Args:
        prompt: Input prompt (put request-specific details last).
        response_model: Pydantic response model.
        model: Azure OpenAI deployment name.
        system_prompt: Static instructions, sent first so they form the
            cacheable prompt prefix.

    Returns:
        Parsed response model.
    """
    # Read deployment name from environment when not provided; do not fallback to a hardcoded name
    model = model or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")


    with _llm_span("chat", model, system_prompt):
        client = get_openai_client()

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        # Prefer structured parsing when supported by the deployment
        try:
            response = client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=response_model,
                **_prompt_cache_kwargs()
            )
            _record_prompt_cache_usage(response)
            record_llm_response(response, "chat", model)

            # Debug: show structured parsed output
            try:
                parsed = response.choices[0].message.parsed
                print("[debug] Structured parsed output:", parsed)
            except Exception:
                print("[debug] Structured response received but could not access parsed field")

            return response.choices[0].message.parsed

        except openai.ContentFilterFinishReasonError as exc:
            # Layer 7: the deployment guardrail withheld the answer.
            raise content_filter.blocked("answer", []) from exc

        except openai.BadRequestError as exc:
            if content_filter.is_content_filter_error(exc):
                raise content_filter.from_prompt_error(exc) from exc
            # Fallback: some Azure deployments/models don't support structured outputs.
            # Request a JSON-only response and parse it with pydantic.
            msg = str(exc)
            if "response_format" in msg or "json_schema" in msg or "Structured Outputs" in msg:
                try:
                    fallback = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        **_prompt_cache_kwargs()
                    )
                except openai.BadRequestError as fallback_exc:
                    if content_filter.is_content_filter_error(fallback_exc):
                        raise content_filter.from_prompt_error(fallback_exc) from fallback_exc
                    raise
                _record_prompt_cache_usage(fallback)
                record_llm_response(fallback, "chat", model)
                content_filter.check_response(fallback)

                text = fallback.choices[0].message.content
                print("[debug] Fallback raw text response:\n", text)

                # Try to extract the first JSON object from the model output
                match = re.search(r"\{.*\}", text, re.S)
                json_text = match.group(0) if match else text

                try:
                    # Handle explicit 'null' responses: return an empty model instance
                    if isinstance(json_text, str) and json_text.strip() in ("null", "None", ""):
                        # Prefer pydantic v2 `model_construct` (no validation) to build an empty model
                        if hasattr(response_model, "model_construct"):
                            return response_model.model_construct()
                        # Fallback: attempt to validate empty dict (may fail if required fields exist)
                        try:
                            return response_model.model_validate({}) if hasattr(response_model, "model_validate") else response_model.parse_obj({})
                        except Exception:
                            raise RuntimeError("Model returned null and cannot construct an empty instance; please check the model schema or use a deployment that supports structured outputs.")

                    # pydantic v2: model_validate_json; v1 fallback to parse_raw
                    if hasattr(response_model, "model_validate_json"):
                        parsed = response_model.model_validate_json(json_text)
                    else:
                        parsed = response_model.parse_raw(json_text)

                    return parsed
                except Exception as e:
                    raise RuntimeError(f"Failed to parse JSON fallback response: {e}\nRaw output:\n{text}") from e

            # Re-raise if it's a different bad request
            raise