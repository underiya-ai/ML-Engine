"""Shared test helpers."""

GATE_STEPS = ("approve_cleaning", "approve_encoding", "approve_scaling", "approve_training")


def approve_plans(client, user, snapshot: dict) -> dict:
    """Approve every plan gate as proposed until the run stops somewhere else; returns the last snapshot."""
    while snapshot.get("status") == "awaiting_approval" and snapshot.get("current_step") in GATE_STEPS:
        response = client.post(f"/api/v1/approvals/{snapshot['approval_id']}/decision",
                               json={"action": "approve"}, headers=user.headers())
        assert response.status_code == 200, response.text
        snapshot = response.json()["workflow"]
    return snapshot
