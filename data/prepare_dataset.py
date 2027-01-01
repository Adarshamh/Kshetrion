
"""
Kshetrion Dataset Preparation.

Converts raw text into tokenized binary datasets.

Output:
    data_storage/processed/train.bin
    data_storage/processed/valid.bin

Format:
    uint16 token IDs.

The tokenizer must already be trained and saved.
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from tokenizer.tokenizer import KshetrionTokenizer


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Dataset Configuration
# ---------------------------------------------------------

RAW_DATA_DIR = Path("data_storage/raw")
TOKENIZER_PATH = Path("tokenizer.json")
OUTPUT_DIR = Path("data_storage/processed")

VOCAB_SIZE = 8192
VALIDATION_SPLIT = 0.05
MIN_TRAIN_TOKENS = 2
MIN_VALIDATION_TOKENS = 2

SUPPORTED_EXTENSIONS = {".txt"}


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

def validate_configuration() -> None:
    """Validate dataset preparation configuration."""

    if VOCAB_SIZE <= 0:
        raise ValueError("VOCAB_SIZE must be greater than zero.")

    if not 0.0 < VALIDATION_SPLIT < 1.0:
        raise ValueError(
            "VALIDATION_SPLIT must be between zero and one."
        )

    if VOCAB_SIZE > np.iinfo(np.uint16).max:
        raise ValueError(
            "Vocabulary size exceeds uint16 storage capacity."
        )


def collect_text_files(raw_data_dir: Path) -> list[Path]:
    """
    Collect supported text files recursively.

    Complexity:
        O(F), where F is the number of directory entries.
    """

    if not raw_data_dir.is_dir():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_data_dir}"
        )

    files = sorted(
        path
        for path in raw_data_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise ValueError(
            f"No supported text files found in {raw_data_dir}"
        )

    return files


def read_text_file(file_path: Path) -> str:
    """Read a UTF-8 text file."""

    try:
        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return file.read()

    except UnicodeDecodeError:
        logger.exception(
            "Invalid UTF-8 text file: %s",
            file_path,
        )
        raise

    except Exception:
        logger.exception(
            "Failed to read text file: %s",
            file_path,
        )
        raise


# ---------------------------------------------------------
# Tokenization
# ---------------------------------------------------------

def encode_corpus(
    tokenizer: KshetrionTokenizer,
    raw_data_dir: Path,
) -> np.ndarray:
    """
    Tokenize all supported raw text files.

    Returns:
        One-dimensional uint16 token array.

    Note:
        Files are processed individually to avoid reading
        the complete raw corpus into memory simultaneously.
    """

    text_files = collect_text_files(raw_data_dir)

    token_chunks = []

    for file_path in text_files:
        logger.info(
            "Processing text file: %s",
            file_path,
        )

        text = read_text_file(file_path)

        if not text.strip():
            logger.warning(
                "Skipping empty text file: %s",
                file_path,
            )
            continue

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        if not token_ids:
            logger.warning(
                "No tokens generated from: %s",
                file_path,
            )
            continue

        if max(token_ids) >= VOCAB_SIZE:
            raise ValueError(
                f"Token ID exceeds configured vocabulary "
                f"in {file_path}."
            )

        # Preserve document boundaries with EOS.
        eos_id = tokenizer._tokenizer.token_to_id("[EOS]")

        if eos_id is None:
            raise ValueError(
                "Tokenizer does not contain the [EOS] token."
            )

        token_ids.append(eos_id)

        token_chunks.append(
            np.asarray(
                token_ids,
                dtype=np.uint16,
            )
        )

    if not token_chunks:
        raise ValueError(
            "No usable text was found in the raw dataset."
        )

    return np.concatenate(token_chunks)


# ---------------------------------------------------------
# Train / Validation Split
# ---------------------------------------------------------

def split_dataset(
    tokens: np.ndarray,
    validation_split: float = VALIDATION_SPLIT,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split tokens into training and validation sets.

    The split is performed at the token-array level.

    Complexity:
        O(N) due to array slicing/copying.

    Note:
        Document-aware splitting is preferable for avoiding
        train-validation leakage. This basic implementation
        is retained as a simple initial pipeline.
    """

    if tokens.ndim != 1:
        raise ValueError("Token array must be one-dimensional.")

    if tokens.size < MIN_TRAIN_TOKENS + MIN_VALIDATION_TOKENS:
        raise ValueError(
            "Insufficient tokens for train/validation splitting."
        )

    if not 0.0 < validation_split < 1.0:
        raise ValueError(
            "validation_split must be between zero and one."
        )

    split_index = int(
        tokens.size * (1.0 - validation_split)
    )

    if split_index < MIN_TRAIN_TOKENS:
        raise ValueError("Insufficient training tokens.")

    if tokens.size - split_index < MIN_VALIDATION_TOKENS:
        raise ValueError("Insufficient validation tokens.")

    train_tokens = tokens[:split_index].copy()
    valid_tokens = tokens[split_index:].copy()

    logger.info(
        "Dataset split: train=%d, validation=%d",
        train_tokens.size,
        valid_tokens.size,
    )

    return train_tokens, valid_tokens


# ---------------------------------------------------------
# Binary File Writing
# ---------------------------------------------------------

def save_binary_atomic(
    tokens: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save token IDs as a uint16 binary file atomically.

    A temporary file is written and validated before replacement.
    """

    if tokens.dtype != np.uint16:
        raise TypeError(
            "Token array must use uint16 dtype."
        )

    if tokens.ndim != 1:
        raise ValueError(
            "Token array must be one-dimensional."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            tokens.tofile(temporary_file)

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        expected_size = tokens.size * np.dtype(np.uint16).itemsize

        if temporary_path.stat().st_size != expected_size:
            raise RuntimeError(
                "Binary dataset file size validation failed."
            )

        verified_tokens = np.memmap(
            temporary_path,
            dtype=np.uint16,
            mode="r",
        )

        try:
            if verified_tokens.size != tokens.size:
                raise RuntimeError(
                    "Saved token count validation failed."
                )

            if not np.array_equal(
                verified_tokens[:min(1000, tokens.size)],
                tokens[:min(1000, tokens.size)],
            ):
                raise RuntimeError(
                    "Saved token data validation failed."
                )

        finally:
            verified_tokens._mmap.close()

        os.replace(
            temporary_path,
            output_path,
        )

        logger.info(
            "Binary dataset saved successfully: %s",
            output_path,
        )

    except Exception:
        logger.exception(
            "Failed to save binary dataset: %s",
            output_path,
        )
        raise

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


# ---------------------------------------------------------
# Main Dataset Preparation
# ---------------------------------------------------------

def prepare_dataset(
    raw_data_dir: Path = RAW_DATA_DIR,
    tokenizer_path: Path = TOKENIZER_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> Tuple[Path, Path]:
    """
    Prepare tokenized training and validation datasets.

    Returns:
        Paths to train.bin and valid.bin.
    """

    try:
        validate_configuration()

        tokenizer = KshetrionTokenizer(
            tokenizer_path=tokenizer_path
        )

        if tokenizer.vocab_size != VOCAB_SIZE:
            raise ValueError(
                f"Tokenizer vocabulary size mismatch: "
                f"expected {VOCAB_SIZE}, "
                f"received {tokenizer.vocab_size}."
            )

        logger.info(
            "Starting Kshetrion dataset preparation."
        )

        tokens = encode_corpus(
            tokenizer=tokenizer,
            raw_data_dir=raw_data_dir,
        )

        train_tokens, valid_tokens = split_dataset(tokens)

        train_path = output_dir / "train.bin"
        valid_path = output_dir / "valid.bin"

        save_binary_atomic(
            train_tokens,
            train_path,
        )

        save_binary_atomic(
            valid_tokens,
            valid_path,
        )

        logger.info(
            "Dataset preparation completed successfully."
        )

        logger.info(
            "Training tokens: %d",
            train_tokens.size,
        )

        logger.info(
            "Validation tokens: %d",
            valid_tokens.size,
        )

        return train_path, valid_path

    except Exception:
        logger.exception(
            "Kshetrion dataset preparation failed."
        )
        raise


# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------

def main() -> None:
    """Execute dataset preparation."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    prepare_dataset()


if __name__ == "__main__":
    main()
