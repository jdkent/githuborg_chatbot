import pytest

from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter


pytestmark = pytest.mark.vcr(filter_headers=["authorization"])


@pytest.mark.integration
def test_fetch_repos_neurostuff(github_token):
    adapter = GitHubSourceAdapter(token=github_token)
    repos = adapter.fetch_org_repos("neurostuff")
    assert isinstance(repos, list)
    assert repos, "expected at least one repository in neurostuff"
    assert all("name" in r for r in repos)
