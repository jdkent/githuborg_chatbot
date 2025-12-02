import pytest

from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter


@pytest.mark.vcr(record_mode="once")
def test_fetch_org_repos_public():
    adapter = GitHubSourceAdapter(token=None)
    repos = adapter.fetch_org_repos("github")
    assert isinstance(repos, list)
    assert any("name" in r for r in repos)


def test_headers_include_api_version():
    adapter = GitHubSourceAdapter(token=None, api_version="2022-11-28")
    headers = adapter._headers()
    assert headers["X-GitHub-Api-Version"] == "2022-11-28"
    assert "application/vnd.github.inertia-preview+json" in headers["Accept"]


def test_fetch_projects_v2_calls_paginate(monkeypatch):
    calls = []

    def fake_paginate(url, params=None):
        calls.append((url, params))
        return [{"id": 1, "number": 10}]

    adapter = GitHubSourceAdapter(token=None)
    monkeypatch.setattr(adapter, "_paginate", fake_paginate)

    projects = list(adapter.fetch_projects_v2("acme"))
    assert projects and projects[0]["id"] == 1
    assert calls and calls[0][0] == "/orgs/acme/projectsV2"
