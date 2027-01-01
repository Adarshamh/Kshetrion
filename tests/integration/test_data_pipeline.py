
"""Integration tests for the Kshetrion dataset preparation pipeline."""

from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

from tokenizer.tokenizer import KshetrionTokenizer
from data import prepare_dataset as dataset_module


@pytest.fixture
def trained_tokenizer(tmp_path):
    """Create a small real BPE tokenizer for integration testing."""

    training_file = tmp_path / "tokenizer_training.txt"
    tokenizer_path = tmp_path / "tokenizer.json"

    corpus = "\n".join(
        [
            f"kshetrion language model training sample number {index} "
            "general english computer science artificial intelligence "
            "knowledge learning evolution transformer neural network"
            for index in range(5000)
        ]
    )

    training_file.write_text(corpus, encoding="utf-8")

    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=2,
        special_tokens=["[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    tokenizer.train_from_iterator(
        [corpus],
        trainer=trainer,
    )

    tokenizer.save(str(tokenizer_path))

    loaded_tokenizer = KshetrionTokenizer(tokenizer_path)

    assert loaded_tokenizer.vocab_size > 0
    assert loaded_tokenizer._tokenizer.token_to_id("[EOS]") is not None

    return tokenizer_path, loaded_tokenizer


@pytest.fixture
def configured_vocabulary(trained_tokenizer, monkeypatch):
    """Use the fixture tokenizer vocabulary without changing production config."""

    tokenizer_path, tokenizer = trained_tokenizer

    monkeypatch.setattr(
        dataset_module,
        "VOCAB_SIZE",
        tokenizer.vocab_size,
    )

    return tokenizer_path, tokenizer


@pytest.fixture
def raw_data_dir(tmp_path):
    """Create a representative raw-text directory."""

    raw_dir = tmp_path / "raw"

    (raw_dir / "nested").mkdir(parents=True)

    (raw_dir / "english.txt").write_text(
        "English language knowledge and communication.",
        encoding="utf-8",
    )

    (raw_dir / "nested" / "computer_science.txt").write_text(
        "Computer science studies algorithms and computation.",
        encoding="utf-8",
    )

    (raw_dir / "ignored.pdf").write_bytes(b"not a text file")

    return raw_dir


# ---------------------------------------------------------
# Configuration and File Collection
# ---------------------------------------------------------

def test_validate_configuration_accepts_valid_values():
    dataset_module.validate_configuration()


def test_collect_text_files_recursively(raw_data_dir):
    files = dataset_module.collect_text_files(raw_data_dir)

    assert len(files) == 2
    assert all(path.suffix == ".txt" for path in files)
    assert files == sorted(files)


def test_collect_text_files_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="Raw data directory"):
        dataset_module.collect_text_files(
            tmp_path / "missing"
        )


def test_collect_text_files_rejects_empty_directory(tmp_path):
    raw_dir = tmp_path / "empty"
    raw_dir.mkdir()

    with pytest.raises(ValueError, match="No supported text files"):
        dataset_module.collect_text_files(raw_dir)


def test_collect_text_files_ignores_unsupported_extensions(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    (raw_dir / "document.pdf").write_bytes(b"pdf")
    (raw_dir / "document.csv").write_text("a,b", encoding="utf-8")

    with pytest.raises(ValueError, match="No supported text files"):
        dataset_module.collect_text_files(raw_dir)


def test_read_text_file_reads_utf8(raw_data_dir):
    file_path = raw_data_dir / "english.txt"

    assert "English language" in dataset_module.read_text_file(file_path)


def test_read_text_file_rejects_invalid_utf8(tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(UnicodeDecodeError):
        dataset_module.read_text_file(file_path)


# ---------------------------------------------------------
# Tokenization
# ---------------------------------------------------------

def test_tokenizer_encodes_and_decodes_text(trained_tokenizer):
    _, tokenizer = trained_tokenizer

    text = "Kshetrion language model"

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    decoded = tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
    )

    assert token_ids
    assert decoded == text


def test_encode_corpus_returns_uint16_tokens(
    configured_vocabulary,
    raw_data_dir,
):
    _, tokenizer = configured_vocabulary

    tokens = dataset_module.encode_corpus(
        tokenizer,
        raw_data_dir,
    )

    assert isinstance(tokens, np.ndarray)
    assert tokens.dtype == np.uint16
    assert tokens.ndim == 1
    assert tokens.size > 0


def test_encode_corpus_appends_eos_per_document(
    configured_vocabulary,
    raw_data_dir,
):
    _, tokenizer = configured_vocabulary

    tokens = dataset_module.encode_corpus(
        tokenizer,
        raw_data_dir,
    )

    eos_id = tokenizer._tokenizer.token_to_id("[EOS]")

    assert eos_id is not None

    assert np.count_nonzero(tokens == eos_id) == 2


def test_encode_corpus_skips_empty_files(
    configured_vocabulary,
    tmp_path,
):
    _, tokenizer = configured_vocabulary

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    (raw_dir / "empty.txt").write_text("", encoding="utf-8")
    (raw_dir / "valid.txt").write_text(
        "This is valid training content.",
        encoding="utf-8",
    )

    tokens = dataset_module.encode_corpus(
        tokenizer,
        raw_dir,
    )

    assert tokens.size > 0


def test_encode_corpus_rejects_corpus_without_usable_text(
    configured_vocabulary,
    tmp_path,
):
    _, tokenizer = configured_vocabulary

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    (raw_dir / "empty.txt").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No usable text"):
        dataset_module.encode_corpus(tokenizer, raw_dir)


def test_encode_corpus_rejects_missing_eos_token(
    configured_vocabulary,
    raw_data_dir,
    monkeypatch,
):
    _, tokenizer = configured_vocabulary

    monkeypatch.setattr(
        tokenizer._tokenizer,
        "token_to_id",
        lambda token: None,
    )

    with pytest.raises(ValueError, match="\\[EOS\\]"):
        dataset_module.encode_corpus(tokenizer, raw_data_dir)


# ---------------------------------------------------------
# Train / Validation Split
# ---------------------------------------------------------

def test_split_dataset_preserves_all_tokens():
    tokens = np.arange(100, dtype=np.uint16)

    train, valid = dataset_module.split_dataset(
        tokens,
        validation_split=0.2,
    )

    assert train.size == 80
    assert valid.size == 20

    reconstructed = np.concatenate([train, valid])

    np.testing.assert_array_equal(reconstructed, tokens)


def test_split_dataset_returns_independent_arrays():
    tokens = np.arange(100, dtype=np.uint16)

    train, valid = dataset_module.split_dataset(tokens)

    assert not np.shares_memory(train, tokens)
    assert not np.shares_memory(valid, tokens)


def test_split_dataset_rejects_non_one_dimensional_array():
    tokens = np.zeros((4, 4), dtype=np.uint16)

    with pytest.raises(ValueError, match="one-dimensional"):
        dataset_module.split_dataset(tokens)


def test_split_dataset_rejects_insufficient_tokens():
    tokens = np.array([1, 2, 3], dtype=np.uint16)

    with pytest.raises(ValueError, match="Insufficient tokens"):
        dataset_module.split_dataset(tokens)


@pytest.mark.parametrize(
    "validation_split",
    [0.0, 1.0, -0.1, 1.1],
)
def test_split_dataset_rejects_invalid_validation_split(
    validation_split,
):
    tokens = np.arange(100, dtype=np.uint16)

    with pytest.raises(ValueError, match="validation_split"):
        dataset_module.split_dataset(
            tokens,
            validation_split=validation_split,
        )


# ---------------------------------------------------------
# Binary Dataset Storage
# ---------------------------------------------------------

def test_save_binary_atomic_writes_valid_uint16_file(tmp_path):
    tokens = np.arange(1000, dtype=np.uint16)
    output_path = tmp_path / "processed" / "train.bin"

    dataset_module.save_binary_atomic(tokens, output_path)

    assert output_path.is_file()
    assert output_path.stat().st_size == tokens.nbytes

    saved_tokens = np.fromfile(
        output_path,
        dtype=np.uint16,
    )

    np.testing.assert_array_equal(saved_tokens, tokens)


def test_save_binary_atomic_creates_parent_directories(tmp_path):
    output_path = tmp_path / "nested" / "processed" / "train.bin"

    tokens = np.arange(10, dtype=np.uint16)

    dataset_module.save_binary_atomic(tokens, output_path)

    assert output_path.is_file()


def test_save_binary_atomic_rejects_wrong_dtype(tmp_path):
    tokens = np.arange(10, dtype=np.int32)

    with pytest.raises(TypeError, match="uint16"):
        dataset_module.save_binary_atomic(
            tokens,
            tmp_path / "train.bin",
        )


def test_save_binary_atomic_rejects_multidimensional_array(tmp_path):
    tokens = np.zeros((2, 5), dtype=np.uint16)

    with pytest.raises(ValueError, match="one-dimensional"):
        dataset_module.save_binary_atomic(
            tokens,
            tmp_path / "train.bin",
        )


def test_save_binary_atomic_replaces_existing_file(tmp_path):
    output_path = tmp_path / "train.bin"

    output_path.write_bytes(b"old-content")

    tokens = np.arange(20, dtype=np.uint16)

    dataset_module.save_binary_atomic(tokens, output_path)

    saved_tokens = np.fromfile(output_path, dtype=np.uint16)

    np.testing.assert_array_equal(saved_tokens, tokens)


def test_save_binary_atomic_cleans_temporary_file_on_failure(
    tmp_path,
    monkeypatch,
):
    output_path = tmp_path / "train.bin"
    original_content = b"original-data"

    output_path.write_bytes(original_content)

    def failing_replace(source, destination):
        raise OSError("Simulated replacement failure")

    monkeypatch.setattr(
        dataset_module.os,
        "replace",
        failing_replace,
    )

    tokens = np.arange(20, dtype=np.uint16)

    with pytest.raises(OSError, match="replacement failure"):
        dataset_module.save_binary_atomic(tokens, output_path)

    assert output_path.read_bytes() == original_content

    temporary_files = list(
        tmp_path.glob(".train_*.tmp")
    )

    assert temporary_files == []


# ---------------------------------------------------------
# End-to-End Dataset Preparation
# ---------------------------------------------------------

def test_prepare_dataset_end_to_end(
    configured_vocabulary,
    raw_data_dir,
    tmp_path,
):
    tokenizer_path, tokenizer = configured_vocabulary

    output_dir = tmp_path / "processed"

    train_path, valid_path = dataset_module.prepare_dataset(
        raw_data_dir=raw_data_dir,
        tokenizer_path=tokenizer_path,
        output_dir=output_dir,
    )

    assert train_path == output_dir / "train.bin"
    assert valid_path == output_dir / "valid.bin"

    assert train_path.is_file()
    assert valid_path.is_file()

    train_tokens = np.fromfile(
        train_path,
        dtype=np.uint16,
    )
    valid_tokens = np.fromfile(
        valid_path,
        dtype=np.uint16,
    )

    assert train_tokens.size >= dataset_module.MIN_TRAIN_TOKENS
    assert valid_tokens.size >= dataset_module.MIN_VALIDATION_TOKENS

    assert train_tokens.size + valid_tokens.size > 0

    assert train_tokens.max() < tokenizer.vocab_size
    assert valid_tokens.max() < tokenizer.vocab_size


def test_prepare_dataset_rejects_missing_tokenizer(
    raw_data_dir,
    tmp_path,
):
    with pytest.raises(FileNotFoundError, match="Tokenizer file not found"):
        dataset_module.prepare_dataset(
            raw_data_dir=raw_data_dir,
            tokenizer_path=tmp_path / "missing.json",
            output_dir=tmp_path / "processed",
        )


def test_prepare_dataset_rejects_vocabulary_mismatch(
    trained_tokenizer,
    raw_data_dir,
    tmp_path,
    monkeypatch,
):
    tokenizer_path, tokenizer = trained_tokenizer

    monkeypatch.setattr(
        dataset_module,
        "VOCAB_SIZE",
        tokenizer.vocab_size + 1,
    )

    with pytest.raises(ValueError, match="vocabulary size mismatch"):
        dataset_module.prepare_dataset(
            raw_data_dir=raw_data_dir,
            tokenizer_path=tokenizer_path,
            output_dir=tmp_path / "processed",
        )


def test_prepare_dataset_outputs_readable_memmap_files(
    configured_vocabulary,
    raw_data_dir,
    tmp_path,
):
    tokenizer_path, _ = configured_vocabulary

    train_path, valid_path = dataset_module.prepare_dataset(
        raw_data_dir=raw_data_dir,
        tokenizer_path=tokenizer_path,
        output_dir=tmp_path / "processed",
    )

    train_map = np.memmap(
        train_path,
        dtype=np.uint16,
        mode="r",
    )

    valid_map = np.memmap(
        valid_path,
        dtype=np.uint16,
        mode="r",
    )

    try:
        assert train_map.size > 0
        assert valid_map.size > 0
    finally:
        train_map._mmap.close()
        valid_map._mmap.close()
