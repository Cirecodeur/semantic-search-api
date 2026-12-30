from app.services.model_manager import ModelManager


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    manager = ModelManager(MODEL_NAME)

    # First loading
    manager.load_model()

    # Second loading: should not reload the model
    manager.load_model()

    # Generate embeddings
    texts = [
        "Logiciel de gestion commerciale",
        "Application de gestion des stocks",
    ]

    embeddings = manager.encode(texts)

    print("\nEmbeddings shape:", embeddings.shape)
    print("Model loaded:", manager.model is not None)


def test_encode_before_loading():
    manager = ModelManager(MODEL_NAME)

    with pytest.raises(RuntimeError):
        manager.encode(["Bonjour"])


def test_encode_calls_model():
    manager = ModelManager(MODEL_NAME)
    fake_model = Mock()

    fake_embeddings = [[0.1, 0.2, 0.3]]

    fake_model.encode.return_value = fake_embeddings

    with patch(
        "app.services.model_manager.SentenceTransformer",
        return_value=fake_model,
    ):
        manager.load_model()

        texts = ["Bonjour"]
        result = manager.encode(texts)

        fake_model.encode.assert_called_once_with(texts)
        assert result == fake_embeddings
        

if __name__ == "__main__":
    main()
