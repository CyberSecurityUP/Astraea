from __future__ import annotations

from enum import Enum

from fastapi import Depends, HTTPException, status


class Role(str, Enum):
    ANALYST = "analyst"
    REVIEWER = "reviewer"
    ADMIN = "admin"
    SUPERADMIN = "superadmin"


ROLE_HIERARCHY: dict[Role, int] = {
    Role.ANALYST: 0,
    Role.REVIEWER: 1,
    Role.ADMIN: 2,
    Role.SUPERADMIN: 3,
}


def has_role(user_role: Role, required: Role) -> bool:
    return ROLE_HIERARCHY.get(user_role, -1) >= ROLE_HIERARCHY.get(required, 999)


def require_role(minimum_role: Role):
    from astraea.api.deps import get_current_user

    async def role_checker(current_user=Depends(get_current_user)):
        user_role = Role(current_user.role)
        if not has_role(user_role, minimum_role):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user_role.value}' insufficient. Minimum required: '{minimum_role.value}'.",
            )
        return current_user

    return role_checker
