import pytest
from qdrant_client.local.qdrant_local import QdrantLocal

from githuborg_chatbot.vectorstore.qdrant import QdrantStore


def make_store(tmp_path):
    client = QdrantLocal(location=":memory:")
    return QdrantStore(client=client, collection="test")


def test_upsert_and_query(tmp_path):
    import uuid

    a_id = str(uuid.uuid4())
    b_id = str(uuid.uuid4())
    store = make_store(tmp_path)
    records = [
        {"id": a_id, "embedding": [0.1, 0.2, 0.3], "type": "issue", "title": "Bug"},
        {"id": b_id, "embedding": [0.9, 0.8, 0.7], "type": "pr", "title": "Feature"},
    ]
    store.upsert(records)

    res = store.query(query_vector=[0.1, 0.2, 0.3], top_k=1)
    assert res
    assert res[0]["id"] == a_id


def test_list_artifacts_filters(tmp_path):
    import uuid

    a_id = str(uuid.uuid4())
    b_id = str(uuid.uuid4())
    store = make_store(tmp_path)
    store.upsert([
        {"id": a_id, "embedding": [0.1, 0.2, 0.3], "type": "issue"},
        {"id": b_id, "embedding": [0.9, 0.8, 0.7], "type": "pr"},
    ])

    issues = store.list_artifacts(filters={"type": "issue"})
    assert len(issues) == 1
    assert issues[0]["id"] == a_id


def test_query_requires_vector(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.query(query_vector=None)


def test_range_filter_string(tmp_path):
    store = make_store(tmp_path)
    store.upsert([{"id": "x", "embedding": [0.1, 0.2, 0.3], "type": "issue", "updated_ts": 1735689600}])
    res = store.list_artifacts(filters={"updated_ts": {"gte": 1704067200, "lte": 1767225600}})
    assert res
