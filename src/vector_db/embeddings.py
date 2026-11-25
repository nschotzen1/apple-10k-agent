"""Turn text into vectors with a local embedding model, and count tokens the way it does.

The only module that imports fastembed. The chunker uses count_tokens to
keep every chunk within max_tokens, because the model silently cuts off
anything longer before making the vector.
"""

from fastembed import TextEmbedding
from tokenizers import Tokenizer


class EmbeddingModel:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = TextEmbedding(model_name)
        # Numbers per vector (384 for bge-small); the store sizes its collection by it.
        self.vector_size: int = self._model.embedding_size
        model_tokenizer = self._model.model.tokenizer
        self.max_tokens: int = model_tokenizer.truncation["max_length"]
        # A separate copy with truncation off: the model's own tokenizer
        # stops counting at max_tokens, which would hide oversize chunks.
        # Copying keeps the model's truncation untouched.
        self._counting_tokenizer = Tokenizer.from_str(model_tokenizer.to_str())
        self._counting_tokenizer.no_truncation()

    def count_tokens(self, text: str) -> int:
        """Tokens the model would read, including the special tokens it adds."""
        return len(self._counting_tokenizer.encode(text).ids)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]
