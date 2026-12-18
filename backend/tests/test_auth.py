def _refresh_with(client, token):
    return client.post("/api/v1/auth/refresh", headers={"Cookie": f"aml_refresh={token}"})


def test_register_login_me(client, register):
    account = register(email="Alice@Example.com")
    assert account.user["email"] == "alice@example.com"

    me = client.get("/api/v1/auth/me", headers=account.headers()).json()
    assert me["memberships"][0]["role"] == "owner"
    assert "dataset:write" in me["memberships"][0]["permissions"]

    login = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "correct-horse-42"})
    assert login.status_code == 200
    assert login.json()["access_token"]


def test_refresh_cookie_is_httponly(client):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "cookie@example.com", "password": "correct-horse-42", "full_name": "C"},
    )
    cookie = response.headers["set-cookie"].lower()
    assert "aml_refresh=" in cookie and "httponly" in cookie and "samesite=strict" in cookie


def test_duplicate_email_rejected(client, register):
    register(email="dup@example.com")
    response = client.post(
        "/api/v1/auth/register", json={"email": "DUP@example.com", "password": "correct-horse-42", "full_name": "X"}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_wrong_password_and_unknown_user_look_the_same(client, register):
    register(email="bob@example.com")
    wrong = client.post("/api/v1/auth/login", json={"email": "bob@example.com", "password": "nope-nope-1"})
    unknown = client.post("/api/v1/auth/login", json={"email": "nobody@example.com", "password": "nope-nope-1"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_weak_password_rejected(client):
    response = client.post(
        "/api/v1/auth/register", json={"email": "weak@example.com", "password": "abcdefghijkl", "full_name": "W"}
    )
    assert response.status_code == 422


def test_protected_route_needs_token(client):
    assert client.get("/api/v1/datasets").status_code == 401
    bad = client.get("/api/v1/datasets", headers={"Authorization": "Bearer not-a-jwt"})
    assert bad.status_code == 401


def test_refresh_rotation_and_reuse_detection(client, register):
    register(email="rot@example.com")
    client.cookies.clear()
    client.post("/api/v1/auth/login", json={"email": "rot@example.com", "password": "correct-horse-42"})
    first = client.cookies.get("aml_refresh")

    rotated = client.post("/api/v1/auth/refresh")
    assert rotated.status_code == 200
    second = client.cookies.get("aml_refresh")
    assert second and second != first

    # Reusing an already-used token -> reuse detected -> the whole family is revoked
    client.cookies.clear()
    assert _refresh_with(client, first).status_code == 401
    assert _refresh_with(client, second).status_code == 401


def test_logout_revokes_refresh_token(client, register):
    register(email="out@example.com")
    client.cookies.clear()
    client.post("/api/v1/auth/login", json={"email": "out@example.com", "password": "correct-horse-42"})
    token = client.cookies.get("aml_refresh")

    assert client.post("/api/v1/auth/logout").status_code == 204
    client.cookies.clear()
    assert _refresh_with(client, token).status_code == 401


def test_request_id_header(client):
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "abc123"
