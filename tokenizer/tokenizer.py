
"""
Kshetrion Tokenizer.

Provides a reusable interface for loading, saving,
encoding and decoding text using a trained BPE tokenizer.

Tokenizer training is handled separately by train_tokenizer.py.
"""

import logging
from pathlib import Path
from typing import List, Union

from tokenizers import Tokenizer as HFTokenizer


logger = logging.getLogger(__name__)


class KshetrionTokenizer:
    """
    Kshetrion tokenizer interface.

    Args:
        tokenizer_path:
            Path to the trained tokenizer JSON file.
    """

    def __init__(
        self,
        tokenizer_path: Union[str, Path],
    ) -> None:

        try:
            if not isinstance(tokenizer_path, (str, Path)):
                raise TypeError(
                    "tokenizer_path must be a string or pathlib.Path."
                )

            self.tokenizer_path = Path(tokenizer_path)

            if not self.tokenizer_path.is_file():
                raise FileNotFoundError(
                    f"Tokenizer file not found: {self.tokenizer_path}"
                )

            self._tokenizer = HFTokenizer.from_file(
                str(self.tokenizer_path)
            )

            self._vocab_size = self._tokenizer.get_vocab_size(
                with_added_tokens=True
            )

            if self._vocab_size <= 0:
                raise ValueError("Tokenizer vocabulary cannot be empty.")

            logger.info(
                "Kshetrion tokenizer loaded successfully. "
                "Vocabulary size: %d",
                self._vocab_size,
            )

        except Exception:
            logger.exception("Failed to initialize Kshetrion tokenizer.")
            raise

    @property
    def vocab_size(self) -> int:
        """Return the tokenizer vocabulary size."""
        return self._vocab_size

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """
        Convert text into token IDs.

        Args:
            text: Input text.
            add_special_tokens: Whether to add configured special tokens.

        Returns:
            List of integer token IDs.
        """

        try:
            if not isinstance(text, str):
                raise TypeError("text must be a string.")

            if not isinstance(add_special_tokens, bool):
                raise TypeError(
                    "add_special_tokens must be a boolean."
                )

            encoding = self._tokenizer.encode(
                text,
                add_special_tokens=add_special_tokens,
            )

            token_ids = encoding.ids

            if any(
                token_id < 0 or token_id >= self._vocab_size
                for token_id in token_ids
            ):
                raise ValueError(
                    "Tokenizer generated an ID outside its vocabulary."
                )

            return token_ids

        except Exception:
            logger.exception("Text encoding failed.")
            raise

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Convert token IDs back into text.

        Args:
            token_ids: Sequence of token IDs.
            skip_special_tokens: Whether to remove special tokens.

        Returns:
            Decoded text.
        """

        try:
            if not isinstance(token_ids, (list, tuple)):
                raise TypeError(
                    "token_ids must be a list or tuple of integers."
                )

            if not isinstance(skip_special_tokens, bool):
                raise TypeError(
                    "skip_special_tokens must be a boolean."
                )

            validated_ids = []

            for token_id in token_ids:
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise TypeError(
                        "Every token ID must be an integer."
                    )

                if token_id < 0 or token_id >= self._vocab_size:
                    raise ValueError(
                        f"Token ID {token_id} is outside vocabulary bounds."
                    )

                validated_ids.append(token_id)

            return self._tokenizer.decode(
                validated_ids,
                skip_special_tokens=skip_special_tokens,
            )

        except Exception:
            logger.exception("Token decoding failed.")
            raise

    def encode_batch(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
    ) -> List[List[int]]:
        """
        Encode multiple text samples.

        Returns:
            List containing token ID sequences.
        """

        try:
            if not isinstance(texts, (list, tuple)):
                raise TypeError("texts must be a list or tuple.")

            if not isinstance(add_special_tokens, bool):
                raise TypeError(
                    "add_special_tokens must be a boolean."
                )

            if not all(isinstance(text, str) for text in texts):
                raise TypeError(
                    "Every item in texts must be a string."
                )

            encodings = self._tokenizer.encode_batch(
                list(texts),
                add_special_tokens=add_special_tokens,
            )

            return [encoding.ids for encoding in encodings]

        except Exception:
            logger.exception("Batch encoding failed.")
            raise

    def get_vocab(self) -> dict:
        """Return the complete tokenizer vocabulary."""
        try:
            return self._tokenizer.get_vocab(
                with_added_tokens=True
            )

        except Exception:
            logger.exception("Failed to retrieve tokenizer vocabulary.")
            raise

    def save(
        self,
        output_path: Union[str, Path],
    ) -> Path:
        """
        Save the tokenizer to a JSON file.

        Args:
            output_path: Destination JSON file path.

        Returns:
            Saved file path.
        """

        try:
            if not isinstance(output_path, (str, Path)):
                raise TypeError(
                    "output_path must be a string or pathlib.Path."
                )

            destination = Path(output_path)

            if destination.suffix.lower() != ".json":
                raise ValueError(
                    "Tokenizer output must use the .json extension."
                )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            self._tokenizer.save(str(destination))

            if not destination.is_file():
                raise RuntimeError(
                    "Tokenizer save operation did not create the file."
                )

            logger.info(
                "Tokenizer saved successfully: %s",
                destination,
            )

            return destination

        except Exception:
            logger.exception("Failed to save tokenizer.")
            raise
