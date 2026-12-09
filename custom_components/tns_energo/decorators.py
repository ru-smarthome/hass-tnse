"""TNS-Energo decorators."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from functools import wraps
from random import randint
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar, overload

import aiohttp
from aiotnse.exceptions import TNSEApiError, TNSEAuthError

from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import UpdateFailed

from .const import API_MAX_TIMEOUT, API_MAX_TRIES, API_RETRY_DELAY, API_TIMEOUT

if TYPE_CHECKING:
    from .coordinator import TNSECoordinator

_TNSECoordinatorT = TypeVar("_TNSECoordinatorT", bound="TNSECoordinator")
_R = TypeVar("_R")
_P = ParamSpec("_P")

_LOGGER = logging.getLogger(__name__)


@overload
def async_retry(
    func: Callable[_P, Awaitable[_R]],
) -> Callable[_P, Coroutine[Any, Any, _R]]: ...


@overload
def async_retry(
    func: None = None,
    *,
    max_tries: int | None = None,
) -> Callable[
    [Callable[_P, Awaitable[_R]]],
    Callable[_P, Coroutine[Any, Any, _R]],
]: ...


def async_retry(
    func: Callable[_P, Awaitable[_R]] | None = None,
    *,
    max_tries: int | None = None,
) -> (
    Callable[_P, Coroutine[Any, Any, _R]]
    | Callable[
        [Callable[_P, Awaitable[_R]]],
        Callable[_P, Coroutine[Any, Any, _R]],
    ]
):
    """Retry async function on transient errors (timeout, API, network).

    TNSEAuthError is never retried — it propagates immediately.
    """

    def _decorator(
        target: Callable[_P, Awaitable[_R]],
    ) -> Callable[_P, Coroutine[Any, Any, _R]]:
        @wraps(target)
        async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            effective_max_tries = (
                max_tries if max_tries is not None else API_MAX_TRIES
            )
            tries = 0
            api_timeout = API_TIMEOUT
            api_retry_delay = API_RETRY_DELAY
            last_error: Exception | None = None
            while True:
                tries += 1
                try:
                    async with asyncio.timeout(api_timeout):
                        return await target(*args, **kwargs)

                except TNSEAuthError:
                    raise

                except TimeoutError as exc:
                    last_error = exc
                    api_timeout = min(
                        (tries + 1) * API_TIMEOUT, API_MAX_TIMEOUT
                    )
                    _LOGGER.debug(
                        "Function %s: Timeout connecting to TNS-Energo API",
                        target.__name__,
                    )

                except (TNSEApiError, aiohttp.ClientError) as exc:
                    last_error = exc
                    _LOGGER.debug(
                        "Function %s: API error (%s)",
                        target.__name__,
                        exc,
                    )

                if tries >= effective_max_tries:
                    raise TNSEApiError(
                        f"Failed after {effective_max_tries} attempts: "
                        f"{target.__name__}: "
                        f"{str(last_error) or type(last_error).__name__}"
                    ) from last_error

                _LOGGER.warning(
                    "Attempt %d/%d for %s failed (%s). "
                    "Wait %d seconds and try again",
                    tries,
                    effective_max_tries,
                    target.__name__,
                    str(last_error) or type(last_error).__name__,
                    api_retry_delay,
                )
                await asyncio.sleep(api_retry_delay)
                api_retry_delay += API_RETRY_DELAY + randint(0, API_RETRY_DELAY)

        return wrapper

    if func is not None:
        return _decorator(func)
    return _decorator


@overload
def async_api_request_handler(
    method: Callable[Concatenate[_TNSECoordinatorT, _P], Awaitable[_R]],
) -> Callable[Concatenate[_TNSECoordinatorT, _P], Coroutine[Any, Any, _R]]: ...


@overload
def async_api_request_handler(
    method: None = None,
    *,
    max_tries: int | None = None,
) -> Callable[
    [Callable[Concatenate[_TNSECoordinatorT, _P], Awaitable[_R]]],
    Callable[Concatenate[_TNSECoordinatorT, _P], Coroutine[Any, Any, _R]],
]: ...


def async_api_request_handler(
    method: (
        Callable[Concatenate[_TNSECoordinatorT, _P], Awaitable[_R]] | None
    ) = None,
    *,
    max_tries: int | None = None,
) -> (
    Callable[Concatenate[_TNSECoordinatorT, _P], Coroutine[Any, Any, _R]]
    | Callable[
        [Callable[Concatenate[_TNSECoordinatorT, _P], Awaitable[_R]]],
        Callable[Concatenate[_TNSECoordinatorT, _P], Coroutine[Any, Any, _R]],
    ]
):
    """Handle API errors with retries for coordinator methods.

    Wraps async_retry with coordinator-specific exception mapping:
    - TNSEAuthError → ConfigEntryAuthFailed
    - TNSEApiError → UpdateFailed
    """

    def _decorator(
        target: Callable[Concatenate[_TNSECoordinatorT, _P], Awaitable[_R]],
    ) -> Callable[Concatenate[_TNSECoordinatorT, _P], Coroutine[Any, Any, _R]]:
        retried = async_retry(target, max_tries=max_tries)

        @wraps(target)
        async def wrapper(
            self: _TNSECoordinatorT, *args: _P.args, **kwargs: _P.kwargs
        ) -> _R:
            try:
                return await retried(self, *args, **kwargs)
            except TNSEAuthError as exc:
                raise ConfigEntryAuthFailed(
                    f"TNS-Energo auth error: {exc}"
                ) from exc
            except TNSEApiError as exc:
                raise UpdateFailed(
                    f"TNS-Energo API error: {exc}"
                ) from exc

        return wrapper

    if method is not None:
        return _decorator(method)
    return _decorator
