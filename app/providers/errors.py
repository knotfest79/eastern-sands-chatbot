class ProviderError(Exception):
    """Base error raised by LLM chat providers."""


class ProviderConfigurationError(ProviderError):
    """Raised when LLM provider configuration is invalid or incomplete."""


class ProviderTimeoutError(ProviderError):
    """Raised when an LLM provider call times out."""


class ProviderRateLimitError(ProviderError):
    """Raised when an LLM provider returns a rate-limit response."""


class ProviderServiceError(ProviderError):
    """Raised when an LLM provider returns a service/server error."""


class ProviderResponseError(ProviderError):
    """Raised when an LLM provider returns a malformed or unexpected response."""
