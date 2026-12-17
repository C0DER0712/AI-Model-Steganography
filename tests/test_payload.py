import pytest
import torch

from utils.payload import (
    SUPPORTED_PAYLOAD_SIZES,
    bit_error_rate,
    file_to_payload,
    generate_payload,
    load_payload,
    payload_dataset,
    payload_to_file,
    payload_to_tensor,
    save_payload,
    sha256_hex,
    tensor_to_payload,
)


@pytest.mark.parametrize("label,num_bytes", SUPPORTED_PAYLOAD_SIZES.items())
def test_generate_payload_supports_required_sizes(label: str, num_bytes: int) -> None:
    payload = generate_payload(label, seed=7)

    assert len(payload) == num_bytes


def test_generate_payload_rejects_unsupported_sizes() -> None:
    with pytest.raises(ValueError, match="Unsupported payload size"):
        generate_payload("96KB")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported payload size"):
        generate_payload(96 * 1024)


def test_payload_tensor_round_trip_is_bit_exact() -> None:
    payload = generate_payload("128KB", seed=123)

    tensor = payload_to_tensor(payload)
    reconstructed = tensor_to_payload(tensor)

    assert tensor.dtype == torch.uint8
    assert tensor.shape == (len(payload) * 8,)
    assert reconstructed == payload
    assert bit_error_rate(payload, reconstructed) == 0.0


def test_tensor_to_payload_rejects_invalid_tensors() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        tensor_to_payload(torch.zeros((1, 8), dtype=torch.uint8))

    with pytest.raises(ValueError, match="divisible by 8"):
        tensor_to_payload(torch.zeros(7, dtype=torch.uint8))

    with pytest.raises(ValueError, match="binary"):
        tensor_to_payload(torch.tensor([0, 1, 2, 0, 0, 0, 0, 0], dtype=torch.uint8))


def test_payload_save_and_load_round_trip(tmp_path) -> None:
    payload = generate_payload("128KB", seed=42)
    path = save_payload(payload, tmp_path / "payload.bin")

    assert load_payload(path) == payload


def test_payload_dataset_returns_reproducible_bit_tensors() -> None:
    first = payload_dataset(2, "128KB", seed=99)
    second = payload_dataset(2, "128KB", seed=99)

    assert len(first) == 2
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert not torch.equal(first[0], first[1])


def test_payload_dataset_rejects_negative_count() -> None:
    with pytest.raises(ValueError, match="count must be non-negative"):
        payload_dataset(-1, "128KB")


def test_bit_error_rate_measures_bit_integrity() -> None:
    original = bytes([0b10101010, 0b11110000])
    recovered = bytes([0b10101011, 0b11110010])

    assert bit_error_rate(original, recovered) == pytest.approx(2 / 16)


def test_bit_error_rate_rejects_size_mismatch() -> None:
    with pytest.raises(ValueError, match="same number of bits"):
        bit_error_rate(bytes([0]), bytes([0, 1]))


def test_sha256_hex_matches_for_bytes_and_file(tmp_path) -> None:
    data = b"exact-recovery-proof"
    path = tmp_path / "blob.bin"
    path.write_bytes(data)

    assert sha256_hex(data) == sha256_hex(path)
    assert len(sha256_hex(data)) == 64


def test_file_payload_round_trip_reconstructs_exact_bytes(tmp_path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(bytes(range(256)) * 37 + b"tail")
    capacity = SUPPORTED_PAYLOAD_SIZES["64KB"]

    payload = file_to_payload(source, capacity)
    assert len(payload) == capacity

    out = tmp_path / "recovered.bin"
    recovered_path, recovered_len = payload_to_file(payload, out)

    assert recovered_len == source.stat().st_size
    assert recovered_path.read_bytes() == source.read_bytes()
    assert sha256_hex(recovered_path) == sha256_hex(source)


def test_file_payload_survives_bit_perfect_channel(tmp_path) -> None:
    # A bit-perfect channel (bytes -> bits -> bytes) must preserve the file,
    # which is the condition the QIM round-trip script verifies by hash.
    source = tmp_path / "doc.txt"
    source.write_bytes(b"blind keyless payload" * 100)
    capacity = SUPPORTED_PAYLOAD_SIZES["64KB"]

    payload = file_to_payload(source, capacity)
    transported = tensor_to_payload(payload_to_tensor(payload))

    out = tmp_path / "out.txt"
    payload_to_file(transported, out)
    assert sha256_hex(out) == sha256_hex(source)


def test_file_to_payload_rejects_oversized_file(tmp_path) -> None:
    source = tmp_path / "big.bin"
    source.write_bytes(b"x" * 2048)

    with pytest.raises(ValueError, match="payload capacity"):
        file_to_payload(source, 1024)
