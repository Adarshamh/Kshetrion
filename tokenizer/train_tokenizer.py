
"""
Kshetrion BPE Tokenizer Training.

Trains a Byte-Level BPE tokenizer using the training corpus.

Input:
    data/train.txt

Output:
    tokenizer.json

BOS and EOS are deliberately not inserted during tokenizer
training. They are handled by the dataset preparation pipeline.
"""

import logging
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Tokenizer Training Configuration
# ---------------------------------------------------------

VOCAB_SIZE = 8192
MIN_FREQUENCY = 2

SPECIAL_TOKENS = [
    "[UNK]",
    "[BOS]",
    "[EOS]",
]

TRAINING_FILE = Path("data/train.txt")
OUTPUT_FILE = Path("tokenizer.json")


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

def validate_training_file(file_path: Path) -> None:
    """
    Validate the tokenizer training corpus.

    Raises:
        FileNotFoundError: If the corpus does not exist.
        ValueError: If the corpus is empty.
    """

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer training file not found: {file_path}"
        )

    if file_path.stat().st_size == 0:
        raise ValueError(
            f"Tokenizer training file is empty: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        if not any(line.strip() for line in file):
            raise ValueError(
                f"Tokenizer training corpus contains no text: {file_path}"
            )


# ---------------------------------------------------------
# Tokenizer Construction
# ---------------------------------------------------------

def create_tokenizer() -> Tokenizer:
    """
    Create a Byte-Level BPE tokenizer.

    Returns:
        Configured Hugging Face Tokenizer.
    """

    tokenizer = Tokenizer(
        models.BPE(
            unk_token="[UNK]"
        )
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = decoders.ByteLevel()

    return tokenizer


# ---------------------------------------------------------
# BPE Training
# ---------------------------------------------------------

def train_tokenizer(
    training_file: Path = TRAINING_FILE,
    output_file: Path = OUTPUT_FILE,
) -> int:
    """
    Train and save the Kshetrion tokenizer.

    Args:
        training_file: Path to the training corpus.
        output_file: Destination tokenizer JSON path.

    Returns:
        Actual tokenizer vocabulary size.

    Note:
        Training processes the corpus through the BPE trainer.
        Memory consumption depends on corpus size and token
        statistics.
    """

    try:
        if not isinstance(training_file, Path):
            raise TypeError("training_file must be pathlib.Path.")

        if not isinstance(output_file, Path):
            raise TypeError("output_file must be pathlib.Path.")

        if VOCAB_SIZE <= 0 or MIN_FREQUENCY <= 0:
            raise ValueError("Invalid tokenizer training configuration.")

        validate_training_file(training_file)

        if output_file.suffix.lower() != ".json":
            raise ValueError("Output file must have a .json extension.")

        logger.info(
            "Starting Kshetrion BPE tokenizer training."
        )

        logger.info(
            "Training corpus: %s | Size: %d bytes",
            training_file,
            training_file.stat().st_size,
        )

        tokenizer = create_tokenizer()

        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=MIN_FREQUENCY,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )

        tokenizer.train(
            files=[str(training_file)],
            trainer=trainer,
        )

        actual_vocab_size = tokenizer.get_vocab_size(
            with_added_tokens=True
        )

        if actual_vocab_size <= 0:
            raise RuntimeError(
                "Tokenizer training produced an empty vocabulary."
            )

        # Verify all required special tokens exist.
        for token in SPECIAL_TOKENS:
            token_id = tokenizer.token_to_id(token)

            if token_id is None:
                raise RuntimeError(
                    f"Required special token missing: {token}"
                )

        # Save to a temporary file first.
        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_file = output_file.with_name(
            f"{output_file.stem}.tmp{output_file.suffix}"
        )

        try:
            tokenizer.save(str(temporary_file))

            if not temporary_file.is_file():
                raise RuntimeError(
                    "Tokenizer temporary file was not created."
                )

            # Verify the saved tokenizer can be loaded.
            verified_tokenizer = Tokenizer.from_file(
                str(temporary_file)
            )

            verified_vocab_size = verified_tokenizer.get_vocab_size(
                with_added_tokens=True
            )

            if verified_vocab_size != actual_vocab_size:
                raise RuntimeError(
                    "Saved tokenizer vocabulary validation failed."
                )

            # Replace the destination only after successful validation.
            temporary_file.replace(output_file)

        finally:
            if temporary_file.exists():
                temporary_file.unlink()

        logger.info(
            "Tokenizer training completed successfully."
        )

        logger.info(
            "Configured vocabulary size: %d",
            VOCAB_SIZE,
        )

        logger.info(
            "Actual vocabulary size: %d",
            actual_vocab_size,
        )

        logger.info(
            "Tokenizer saved to: %s",
            output_file,
        )

        if actual_vocab_size < VOCAB_SIZE:
            logger.warning(
                "Actual vocabulary is smaller than the configured "
                "maximum. This can happen with a limited training corpus."
            )

        return actual_vocab_size

    except Exception:
        logger.exception(
            "Kshetrion tokenizer training failed."
        )
        raise


# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------

def main() -> None:
    """Execute tokenizer training."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    train_tokenizer()


if __name__ == "__main__":
    main()
