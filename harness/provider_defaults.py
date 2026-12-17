"""Single fallback for the run provider endpoint.

``configs/provider.json`` is the only source of truth for model,
endpoint, key and reasoning mode. When a config dict carries no
``base_url`` at all (legacy/minimal configs), every consumer falls
back to this one constant instead of each hardcoding its own (the
former per-site defaults pointed at the retired Direct Meta endpoint
and could silently diverge).
"""

from __future__ import annotations

DEFAULT_PROVIDER_BASE_URL = "https://openrouter.ai/api/v1"
