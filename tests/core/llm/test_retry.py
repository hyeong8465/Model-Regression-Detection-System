import pytest

from core.llm.retry import with_retry, with_retry_async


class _FlakyError(Exception):
    pass


class _OtherError(Exception):
    pass


def test_with_retry_succeeds_after_transient_failures(mocker):
    sleep_mock = mocker.patch("core.llm.retry.time.sleep")
    calls = {"count": 0}

    def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise _FlakyError("boom")
        return "ok"

    result = with_retry(flaky, exceptions=(_FlakyError,), max_retries=3)

    assert result == "ok"
    assert calls["count"] == 3
    assert sleep_mock.call_count == 2
    sleep_mock.assert_any_call(1.0)
    sleep_mock.assert_any_call(2.0)


def test_with_retry_raises_after_max_retries(mocker):
    mocker.patch("core.llm.retry.time.sleep")

    def always_fails():
        raise _FlakyError("boom")

    with pytest.raises(_FlakyError):
        with_retry(always_fails, exceptions=(_FlakyError,), max_retries=3)


def test_with_retry_does_not_catch_unlisted_exceptions(mocker):
    mocker.patch("core.llm.retry.time.sleep")

    def raises_other():
        raise _OtherError("not retryable")

    with pytest.raises(_OtherError):
        with_retry(raises_other, exceptions=(_FlakyError,), max_retries=3)


async def test_with_retry_async_succeeds_after_transient_failures(mocker):
    sleep_mock = mocker.patch("core.llm.retry.asyncio.sleep", new_callable=mocker.AsyncMock)
    calls = {"count": 0}

    async def flaky():
        calls["count"] += 1
        if calls["count"] < 2:
            raise _FlakyError("boom")
        return "ok"

    result = await with_retry_async(flaky, exceptions=(_FlakyError,), max_retries=3)

    assert result == "ok"
    assert calls["count"] == 2
    sleep_mock.assert_awaited_once_with(1.0)


async def test_with_retry_async_raises_after_max_retries(mocker):
    mocker.patch("core.llm.retry.asyncio.sleep", new_callable=mocker.AsyncMock)

    async def always_fails():
        raise _FlakyError("boom")

    with pytest.raises(_FlakyError):
        await with_retry_async(always_fails, exceptions=(_FlakyError,), max_retries=3)
