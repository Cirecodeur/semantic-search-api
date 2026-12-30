
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock, patch

import pytest

from app.services.model_manager import ModelManager


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def test_get_model_before_loading():
    manager = ModelManager(MODEL_NAME)

    with pytest.raises(RuntimeError):
        manager.get_model()


def test_model_is_loaded_only_once():
    manager = ModelManager(MODEL_NAME)
    fake_model = Mock()

    with patch(
        "app.services.model_manager.SentenceTransformer",
        return_value=fake_model,
    ) as model_constructor:

        manager.load_model()
        manager.load_model()

        assert manager.get_model() is fake_model
        assert model_constructor.call_count == 1


def test_concurrent_loading():
    manager = ModelManager(MODEL_NAME)
    fake_model = Mock()

    # All threads will start loading at approximately the same time.
    workers_count = 8
    barrier = Barrier(workers_count)

    def load_model():
        barrier.wait()
        manager.load_model()

    with patch(
        "app.services.model_manager.SentenceTransformer",
        return_value=fake_model,
        side_effect=lambda _: (time.sleep(0.2), fake_model)[1],
    ) as model_constructor:

        with ThreadPoolExecutor(max_workers=workers_count) as executor:
            futures = [
                executor.submit(load_model)
                for _ in range(workers_count)
            ]

            for future in futures:
                future.result()

        assert manager.get_model() is fake_model
        assert model_constructor.call_count == 1
