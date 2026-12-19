"""RBAC: role -> permissions, kept in one place so it is easy to change later."""

_VIEWER = {"workspace:read", "project:read", "dataset:read", "workflow:read", "member:read", "model:read"}
_MEMBER = _VIEWER | {"dataset:write", "workflow:write", "workflow:approve", "model:write", "model:predict"}
_ADMIN = _MEMBER | {"workspace:write", "project:write", "member:manage", "model:deploy", "apikey:manage"}
_OWNER = _ADMIN | {"organization:delete"}

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset(_VIEWER),
    "member": frozenset(_MEMBER),
    "admin": frozenset(_ADMIN),
    "owner": frozenset(_OWNER),
}


def has_permission(role: str, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def permissions_for(role: str) -> list[str]:
    return sorted(ROLE_PERMISSIONS.get(role, frozenset()))
