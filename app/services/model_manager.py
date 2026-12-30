
from threading import Lock

from sentence_transformers import SentenceTransformer


class ModelManager:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self._lock = Lock()

    def load_model(self) -> None:
        """Load the embedding model into memory safely."""

        # Fast check: avoid acquiring the lock if already loaded.
        if self.model is not None:
            print("Model already loaded.")
            return

        # Only one thread can enter this block at a time.
        with self._lock:

            # Check again because another thread may have loaded it.
            if self.model is not None:
                print("Model already loaded.")
                return

            print(f"Loading model: {self.model_name}")

            model = SentenceTransformer(self.model_name)

            self.model = model

            print("Model loaded successfully.")

    def get_model(self) -> SentenceTransformer:
        """Return the loaded model."""
        if self.model is None:
            raise RuntimeError("Model has not been loaded.")

        return self.model

    def encode(self, texts: list[str]):
        """Generate embeddings for a list of texts."""
        model = self.get_model()
        return model.encode(texts)
