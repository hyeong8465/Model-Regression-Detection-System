import pytest

from core.providers.base import ModelProvider, ProviderError, ProviderResponse


def test_provider_response_holds_fields():
    response = ProviderResponse(
        text="hello", input_tokens=10, output_tokens=5, latency_ms=123.4
    )
    assert response.text == "hello"
    assert response.input_tokens == 10
    assert response.output_tokens == 5
    assert response.latency_ms == 123.4


def test_model_provider_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        ModelProvider()


def test_provider_error_is_an_exception():
    assert issubclass(ProviderError, Exception)
