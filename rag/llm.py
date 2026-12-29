"""
LLM configuration for the research graph (generator) and the evals (judge)

Generator:
- Generates the research note for users on every research question using sources

Judge:
- Scores the note during weekly evals and feeds it into MLflow

Provider and model are determined in env
"""

import json
import os
import re
from dataclasses import dataclass

import openai

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
}
MAX_RETRIES = 3  # wait out a 429 retry-after
TIMEOUT_SECONDS = 60


class LLMConfigError(RuntimeError):
    """A provider, model or key is missing or unusable."""


class LLMError(RuntimeError):
    """The provider failed or returned something unusable."""


@dataclass
class LLM:
    client: openai.OpenAI
    provider: str
    model: str

    def complete(self, system: str, user: str, schema: dict, max_tokens: int) -> tuple[dict, str]:
        """Send request for chat completion"""
        try:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0, max_completion_tokens=max_tokens,
                reasoning_effort="low", 
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "reply", "strict": True, "schema": schema}},
            )
        except openai.APIError as e:
            status = getattr(e, "status_code", None)
            raise LLMError(f"{self.provider} {self.model}: {type(e).__name__}"
                           + (f" (HTTP {status})" if status else "")) from e
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise LLMError(f"{self.provider} {self.model}: incomplete reply (finish_reason={choice.finish_reason})")
        try:
            return json.loads(choice.message.content), response.model
        except (TypeError, ValueError) as e:
            raise LLMError(f"{self.provider} {self.model}: reply was not JSON") from e


def _setting(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise LLMConfigError(f"{name} is not set (see .env.example)")
    return value


def model_family(model: str) -> str:
    """'openai/gpt-oss-120b' -> 'gpt', 'gemini-3.8-flash' -> 'gemini'"""
    return re.match(r"[a-z]*", model.split("/")[-1].lower()).group()


def _load(role: str) -> LLM:
    provider = _setting(f"BEACON_{role}_PROVIDER").lower()
    model = _setting(f"BEACON_{role}_MODEL")
    if provider not in PROVIDERS:
        raise LLMConfigError(f"BEACON_{role}_PROVIDER is {provider!r}, expected one of {sorted(PROVIDERS)}")
    base_url, key_name = PROVIDERS[provider]
    client = openai.OpenAI(api_key=_setting(key_name), base_url=base_url, max_retries=MAX_RETRIES,
                           timeout=TIMEOUT_SECONDS)
    return LLM(client, provider, model)


def load_generator() -> LLM:
    return _load("GENERATOR")


def load_judge() -> LLM:
    """The judge has to be another model family so it isn't grading its own writing."""
    judge, generator = _load("JUDGE"), _setting("BEACON_GENERATOR_MODEL")
    if model_family(judge.model) == model_family(generator):
        raise LLMConfigError(f"Judge {judge.model} and generator {generator} are the same model family")
    return judge