from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import get_settings

# In-memory (single process). Phase 8 me workers ke saath DB/shared store pe jayega.
limiter = Limiter(key_func=get_remote_address, enabled=get_settings().rate_limit_enabled)
