from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def rate_limit_stub(client_id: str | None = None) -> None:
    # TODO: Replace with real rate limiting (e.g., Redis-backed token bucket).
    logger.debug("rate_limit_stub called for %s", client_id)
