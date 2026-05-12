from rag_assessment.embeddings import LocalEmbeddingModel
from rag_assessment.mocks import GenerativeModel, TextEmbeddingModel


def test_text_embedding_model_returns_embedding_objects():
    embedding_backend = LocalEmbeddingModel()
    model = TextEmbeddingModel.from_pretrained("mock-model", embedding_backend)

    embeddings = model.get_embeddings(["alpha beta"])

    assert len(embeddings) == 1
    assert isinstance(embeddings[0].values, list)
    assert len(embeddings[0].values) > 0


def test_generative_model_rewrites_release_query():
    model = GenerativeModel("mock-generator")

    response = model.generate_content("USER_QUERY: How are releases made safer?")

    assert "canary deployment" in response.text
    assert "rollback" in response.text
