from githuborg_chatbot.embeddings.service import EmbeddingService


def test_embedding_service_with_custom_embedder():
    def embed_fn(texts):
        return [[float(len(t))] for t in texts]

    svc = EmbeddingService(provider="mock", model="na", embedder=embed_fn)
    recs = svc.embed([{"chunk": "abc"}, {"chunk": ""}])
    assert recs[0]["embedding"] == [3.0]
    assert recs[1]["embedding"] == [0.0]
