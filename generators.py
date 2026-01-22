"""
Unified code generation for OpenAI, Anthropic, Gemini, DeepSeek, and OpenRouter models.
"""

import os
import time
from abc import ABC, abstractmethod

from openai import OpenAI, RateLimitError
import anthropic

# OpenAI 429 retry settings (for rate limits only; insufficient_quota is not retried)
OPENAI_RATE_LIMIT_RETRIES = 3
OPENAI_RATE_LIMIT_BASE_DELAY = 2.0


class BaseCodeGenerator(ABC):
    """Base class for LLM code generation."""

    @abstractmethod
    def generate_code(self, prompt: str) -> str:
        """Generate code for a single prompt."""
        pass


class OpenAIGenerator(BaseCodeGenerator):
    """Code generation using OpenAI API."""

    def __init__(self, model: str, temperature: float = 1.0):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def generate_code(self, prompt: str) -> str:
        last_error = None
        for attempt in range(OPENAI_RATE_LIMIT_RETRIES + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                )
                return completion.choices[0].message.content or ""
            except RateLimitError as e:
                last_error = e
                err_str = str(e).lower()
                if "insufficient_quota" in err_str or "quota" in err_str:
                    return (
                        "ERROR: OpenAI quota exceeded (429). "
                        "Add billing or check usage: https://platform.openai.com/account/billing"
                    )
                if attempt < OPENAI_RATE_LIMIT_RETRIES:
                    delay = OPENAI_RATE_LIMIT_BASE_DELAY * (2**attempt)
                    time.sleep(delay)
                else:
                    return (
                        f"ERROR: OpenAI rate limit (429) after {OPENAI_RATE_LIMIT_RETRIES + 1} attempts. "
                        "Reduce concurrency or wait before retrying."
                    )
            except Exception as e:
                return f"ERROR: {e!s}"
        return f"ERROR: {last_error!s}"


class AnthropicGenerator(BaseCodeGenerator):
    """Code generation using Anthropic API (Claude models)."""

    DEFAULT_MAX_TOKENS = 4096

    def __init__(self, model: str, temperature: float = 1.0, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.client = anthropic.Anthropic()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate_code(self, prompt: str) -> str:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            if response.content and len(response.content) > 0:
                block = response.content[0]
                if hasattr(block, "text"):
                    return block.text
            return ""
        except Exception as e:
            return f"ERROR: {str(e)}"


class GeminiGenerator(BaseCodeGenerator):
    """Code generation using Google Gemini API."""

    DEFAULT_MAX_TOKENS = 4096

    def __init__(self, model: str, temperature: float = 1.0, max_tokens: int = DEFAULT_MAX_TOKENS):
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise ImportError(
                "Gemini support requires 'google-genai'. Install with: pip install google-genai"
            ) from e
        self._types = types
        self.client = genai.Client()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate_code(self, prompt: str) -> str:
        try:
            config = self._types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            )
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            if response and hasattr(response, "text") and response.text:
                return response.text
            return ""
        except Exception as e:
            return f"ERROR: {str(e)}"


class DeepSeekGenerator(BaseCodeGenerator):
    """Code generation using DeepSeek API (OpenAI-compatible)."""

    DEFAULT_BASE_URL = "https://api.deepseek.com"
    DEFAULT_MAX_TOKENS = 4096

    def __init__(self, model: str, temperature: float = 1.0, max_tokens: int = DEFAULT_MAX_TOKENS):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError(
                "DeepSeek requires DEEPSEEK_API_KEY environment variable."
            )
        self.client = OpenAI(api_key=api_key, base_url=self.DEFAULT_BASE_URL)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate_code(self, prompt: str) -> str:
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return completion.choices[0].message.content or ""
        except Exception as e:
            return f"ERROR: {str(e)}"


class OpenRouterGenerator(BaseCodeGenerator):
    """Code generation using OpenRouter API (OpenAI-compatible, provides access to 300+ models)."""

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_MAX_TOKENS = 4096

    def __init__(self, model: str, temperature: float = 1.0, max_tokens: int = DEFAULT_MAX_TOKENS):
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenRouter requires OPENROUTER_API_KEY environment variable. "
                "Get your key at: https://openrouter.ai/keys"
            )
        self.client = OpenAI(api_key=api_key, base_url=self.DEFAULT_BASE_URL)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate_code(self, prompt: str) -> str:
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return completion.choices[0].message.content or ""
        except Exception as e:
            return f"ERROR: {str(e)}"


def create_generator(
    provider: str,
    model: str,
    temperature: float = 1.0,
    max_tokens: int = AnthropicGenerator.DEFAULT_MAX_TOKENS,
) -> BaseCodeGenerator:
    """Create a code generator for the given provider."""
    provider = provider.lower()
    if provider == "openai":
        return OpenAIGenerator(model=model, temperature=temperature)
    if provider == "anthropic":
        return AnthropicGenerator(
            model=model, temperature=temperature, max_tokens=max_tokens
        )
    if provider == "gemini":
        return GeminiGenerator(
            model=model, temperature=temperature, max_tokens=max_tokens
        )
    if provider == "deepseek":
        return DeepSeekGenerator(
            model=model, temperature=temperature, max_tokens=max_tokens
        )
    if provider == "openrouter":
        return OpenRouterGenerator(
            model=model, temperature=temperature, max_tokens=max_tokens
        )
    raise ValueError(
        f"Unknown provider: {provider}. Use 'openai', 'anthropic', 'gemini', 'deepseek', or 'openrouter'."
    )
