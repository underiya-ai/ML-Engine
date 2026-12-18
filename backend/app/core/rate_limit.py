from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import get_settings

# In-memory (single process). Moves to a shared store with the workers in Phase 8.
limiter = Limiter(key_func=get_remote_address, enabled=get_settings().rate_limit_enabled)
