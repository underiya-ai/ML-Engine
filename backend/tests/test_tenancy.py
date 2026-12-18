def test_other_tenant_cannot_see_dataset(client, register):
    alice, bob = register(), register()
    dataset_id = alice.upload().json()["id"]

    for path in ("", "/preview", "/download", "/eda", "/report"):
        response = client.get(f"/api/v1/datasets/{dataset_id}{path}", headers=bob.headers())
        assert response.status_code == 404, path

    assert client.delete(f"/api/v1/datasets/{dataset_id}", headers=bob.headers()).status_code == 404
    assert client.get("/api/v1/datasets", headers=bob.headers()).json()["total"] == 0
    assert client.get("/api/v1/datasets", headers=alice.headers()).json()["total"] == 1


def test_cannot_switch_into_foreign_org_with_header(client, register):
    alice, bob = register(), register()
    dataset_id = alice.upload().json()["id"]

    response = client.get(f"/api/v1/datasets/{dataset_id}", headers=bob.headers(org_id=alice.org_id))
    assert response.status_code == 404
    assert client.get("/api/v1/workspaces", headers=bob.headers(org_id=alice.org_id)).status_code == 404


def test_other_tenant_cannot_touch_workflow(client, register):
    alice, bob = register(), register()
    dataset_id = alice.upload().json()["id"]
    workflow_id = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers()).json()["id"]

    assert client.get(f"/api/v1/workflows/{workflow_id}", headers=bob.headers()).status_code == 404
    resume = client.post(f"/api/v1/workflows/{workflow_id}/resume", json={"selected_columns_to_remove": []},
                         headers=bob.headers())
    assert resume.status_code == 404
    assert client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=bob.headers()).status_code == 404


def test_viewer_can_read_but_not_write(client, register):
    alice = register()
    viewer = register(email="viewer@example.com")
    alice.upload()

    added = client.post(f"/api/v1/organizations/{alice.org_id}/members",
                        json={"email": "viewer@example.com", "role": "viewer"}, headers=alice.headers())
    assert added.status_code == 201

    as_viewer = viewer.headers(org_id=alice.org_id)
    datasets = client.get("/api/v1/datasets", headers=as_viewer).json()
    assert datasets["total"] == 1

    assert viewer.upload(org_id=alice.org_id).status_code == 403
    start = client.post("/api/v1/workflows", json={"dataset_id": datasets["items"][0]["id"]}, headers=as_viewer)
    assert start.status_code == 403
    assert client.post("/api/v1/workspaces", json={"name": "X"}, headers=as_viewer).status_code == 403


def test_member_cannot_manage_workspaces_or_members(client, register):
    alice = register()
    member = register(email="member@example.com")
    client.post(f"/api/v1/organizations/{alice.org_id}/members",
                json={"email": "member@example.com", "role": "member"}, headers=alice.headers())

    as_member = member.headers(org_id=alice.org_id)
    assert client.post("/api/v1/workspaces", json={"name": "Team"}, headers=as_member).status_code == 403
    invite = client.post(f"/api/v1/organizations/{alice.org_id}/members",
                         json={"email": "x@example.com", "role": "viewer"}, headers=as_member)
    assert invite.status_code == 403
    assert member.upload(org_id=alice.org_id).status_code == 201


def test_last_owner_cannot_be_demoted(client, register):
    alice = register()
    response = client.patch(f"/api/v1/organizations/{alice.org_id}/members/{alice.user['id']}",
                            json={"role": "admin"}, headers=alice.headers())
    assert response.status_code == 400


def test_workspaces_isolate_datasets(client, register):
    alice = register()
    alice.upload()
    ws = client.post("/api/v1/workspaces", json={"name": "Second"}, headers=alice.headers()).json()

    in_second = client.get("/api/v1/datasets", headers={**alice.headers(), "X-Workspace-ID": ws["id"]}).json()
    assert in_second["total"] == 0

    projects = client.post(f"/api/v1/workspaces/{ws['id']}/projects", json={"name": "Churn"}, headers=alice.headers())
    assert projects.status_code == 201
