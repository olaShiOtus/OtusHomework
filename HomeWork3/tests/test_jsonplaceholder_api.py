"""Contract tests for the JSONPlaceholder posts API."""

import pytest
import requests


BASE_URL = "https://jsonplaceholder.typicode.com"
REQUEST_TIMEOUT = 15


@pytest.fixture(scope="module")
def api_session():
    with requests.Session() as session:
        yield session


def assert_post_contract(post):
    assert isinstance(post, dict)
    assert isinstance(post["userId"], int)
    assert isinstance(post["id"], int)
    assert isinstance(post["title"], str)
    assert isinstance(post["body"], str)


def test_list_posts_matches_contract(api_session):
    response = api_session.get(f"{BASE_URL}/posts", timeout=REQUEST_TIMEOUT)

    assert response.status_code == 200
    posts = response.json()
    assert isinstance(posts, list)
    assert posts
    for post in posts:
        assert_post_contract(post)


def test_get_post_matches_contract(api_session):
    response = api_session.get(f"{BASE_URL}/posts/1", timeout=REQUEST_TIMEOUT)

    assert response.status_code == 200
    post = response.json()
    assert_post_contract(post)
    assert post["id"] == 1


def test_create_post_matches_contract(api_session):
    payload = {
        "userId": 1,
        "title": "pytest contract test",
        "body": "A post created for the API contract test.",
    }
    response = api_session.post(
        f"{BASE_URL}/posts",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )

    assert response.status_code == 201
    created_post = response.json()
    assert_post_contract(created_post)
    assert created_post["userId"] == payload["userId"]
    assert created_post["title"] == payload["title"]
    assert created_post["body"] == payload["body"]
