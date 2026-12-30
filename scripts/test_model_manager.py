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


if __name__ == "__main__":
    main()
