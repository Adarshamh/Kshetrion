
"""
Kshetrion Memory-Mapped Dataset.

Loads tokenized data from a binary file using NumPy memory mapping.

Expected format:
    One-dimensional uint16 token IDs.

Training sample:
    Input  = tokens[start : start + sequence_length]
    Target = tokens[start + 1 : start + sequence_length + 1]

This supports autoregressive next-token prediction.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


logger = logging.getLogger(__name__)


class MemmapDataset(Dataset):
    """
    Memory-mapped dataset for autoregressive language-model training.

    Args:
        data_path:
            Path to the binary tokenized dataset.

        sequence_length:
            Number of input tokens per training sample.

        vocab_size:
            Configured tokenizer vocabulary size.

    Notes:
        The binary file must contain uint16 token IDs.
        The dataset does not load the complete file into RAM.
    """

    def __init__(
        self,
        data_path: Path,
        sequence_length: int = 512,
        vocab_size: int = 8192,
    ) -> None:

        try:
            if not isinstance(data_path, (str, Path)):
                raise TypeError(
                    "data_path must be a string or pathlib.Path."
                )

            if (
                isinstance(sequence_length, bool)
                or not isinstance(sequence_length, int)
                or sequence_length <= 0
            ):
                raise ValueError(
                    "sequence_length must be a positive integer."
                )

            if (
                isinstance(vocab_size, bool)
                or not isinstance(vocab_size, int)
                or vocab_size <= 0
            ):
                raise ValueError(
                    "vocab_size must be a positive integer."
                )

            self.data_path = Path(data_path)

            if not self.data_path.is_file():
                raise FileNotFoundError(
                    f"Tokenized dataset not found: {self.data_path}"
                )

            self.sequence_length = sequence_length
            self.vocab_size = vocab_size
            self.dtype = np.dtype(np.uint16)

            file_size = self.data_path.stat().st_size

            if file_size == 0:
                raise ValueError(
                    "Tokenized dataset file is empty."
                )

            if file_size % self.dtype.itemsize != 0:
                raise ValueError(
                    "Dataset file size is not compatible with uint16."
                )

            self.total_tokens = (
                file_size // self.dtype.itemsize
            )

            if self.total_tokens <= sequence_length:
                raise ValueError(
                    "Dataset must contain more tokens than "
                    "the configured sequence length."
                )

            self._data: Optional[np.memmap] = None

            # Open the memory map without loading the entire dataset.
            self._open_memmap()

            logger.info(
                "MemmapDataset initialized: path=%s, "
                "tokens=%d, sequence_length=%d, vocab_size=%d",
                self.data_path,
                self.total_tokens,
                self.sequence_length,
                self.vocab_size,
            )

        except Exception:
            logger.exception(
                "Failed to initialize MemmapDataset."
            )
            raise

    def _open_memmap(self) -> None:
        """Open the binary dataset as a read-only memory map."""

        try:
            if self._data is None:
                self._data = np.memmap(
                    self.data_path,
                    dtype=self.dtype,
                    mode="r",
                )

        except Exception:
            logger.exception(
                "Failed to open memory-mapped dataset: %s",
                self.data_path,
            )
            raise

    def __len__(self) -> int:
        """
        Return the number of valid training windows.

        Complexity: O(1).
        """

        return self.total_tokens - self.sequence_length

    def __getitem__(self, index: int):
        """
        Retrieve an input-target training pair.

        Returns:
            input_ids: Long tensor of shape (sequence_length,).
            target_ids: Long tensor of shape (sequence_length,).

        Complexity:
            O(sequence_length) per sample.

        Space:
            O(sequence_length) temporary memory per sample.
        """

        try:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError(
                    "Dataset index must be an integer."
                )

            if index < 0:
                index += len(self)

            if index < 0 or index >= len(self):
                raise IndexError(
                    f"Dataset index out of range: {index}"
                )

            self._open_memmap()

            start = index
            end = start + self.sequence_length + 1

            token_window = self._data[start:end]

            if len(token_window) != self.sequence_length + 1:
                raise RuntimeError(
                    "Unexpected token window length."
                )

            # Copy the read-only memory-mapped slice before
            # converting it into PyTorch tensors.
            token_window = np.array(
                token_window,
                dtype=np.int64,
                copy=True,
            )

            # Validate token IDs in the selected training window.
            if np.any(token_window >= self.vocab_size):
                raise ValueError(
                    "Dataset contains token IDs outside "
                    "the configured vocabulary."
                )

            input_ids = torch.from_numpy(
                token_window[:-1]
            )

            target_ids = torch.from_numpy(
                token_window[1:]
            )

            return input_ids, target_ids

        except Exception:
            logger.exception(
                "Failed to retrieve dataset sample at index %s.",
                index,
            )
            raise

    def close(self) -> None:
        """Close the underlying memory-mapped file."""

        try:
            if self._data is not None:
                mmap_handle = getattr(
                    self._data,
                    "_mmap",
                    None,
                )

                if mmap_handle is not None:
                    mmap_handle.close()

                self._data = None

                logger.info(
                    "Memory-mapped dataset closed: %s",
                    self.data_path,
                )

        except Exception:
            logger.exception(
                "Failed to close memory-mapped dataset."
            )
            raise

    def __getstate__(self) -> dict:
        """
        Prepare dataset state for multiprocessing workers.

        Each worker reopens its own memory map.
        """

        state = self.__dict__.copy()
        state["_data"] = None
        return state

    def __del__(self) -> None:
        """Release the memory map when the dataset is destroyed."""

        try:
            self.close()
        except Exception:
            pass
