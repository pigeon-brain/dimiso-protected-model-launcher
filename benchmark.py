"""Exercise the launcher on a local model and write a shareable results file."""

import argparse
from contextlib import contextmanager
import io
import json
from pathlib import Path
import platform
import secrets
import statistics
import struct
import tempfile
import time
import zipfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from launcher import (
    MAGIC,
    NONCE_BYTES,
    SIGNATURE_BYTES,
    Rejected,
    generate,
    make_archive,
    read_manifest,
    seal_archive,
    verified_checkpoint,
    verify,
)


@contextmanager
def flip_byte(path, offset):
    with path.open("r+b") as stream:
        stream.seek(offset)
        before = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([before[0] ^ 1]))
    try:
        yield
    finally:
        with path.open("r+b") as stream:
            stream.seek(offset)
            stream.write(before)


def record(operation, expected):
    start = time.perf_counter_ns()
    try:
        operation()
        outcome = "accepted"
    except Rejected as error:
        outcome = str(error)
    seconds = (time.perf_counter_ns() - start) / 1e9
    if outcome != expected:
        raise AssertionError(f"Expected {expected}, got {outcome}")
    return {"outcome": outcome, "seconds": seconds}


def run(model, scratch, device):
    vendor = Ed25519PrivateKey.generate()
    public = vendor.public_key()
    other_key = Ed25519PrivateKey.generate()
    aes = secrets.token_bytes(32)
    print("Packing local checkpoint", flush=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        current = root / "current.sml"
        full_archive = root / "checkpoint.zip"
        make_archive(model, full_archive)
        old = root / "old.sml"
        seal_archive(full_archive, current, 2, vendor, aes)
        seal_archive(full_archive, old, 1, vendor, aes)
        full_archive.unlink()
        with current.open("rb") as source:
            header, manifest = read_manifest(source, public, 2)
            source.seek(len(header))
            signature = source.read(SIGNATURE_BYTES)
            offset = source.tell() + NONCE_BYTES
        signed_header = header + signature
        archive = root / "old.zip"
        with zipfile.ZipFile(archive, "x") as fixture:
            fixture.writestr("version-fixture.txt", "A previously approved package")
        assert verify(old, public, 1, aes)["version"] == 1
        print("Benchmarking full-package verification", flush=True)
        tests = {}
        tests["normal_full_checkpoint"] = [
            record(lambda: verify(current, public, 2, aes), "accepted")
            for _ in range(5)
        ]
        tests["modified_ciphertext"] = []
        for pos in (1, 2, 3):
            with flip_byte(current, offset + manifest["bytes"] * pos // 4):
                tests["modified_ciphertext"].append(
                    record(lambda: verify(current, public, 2, aes), "authentication_failed")
                )
        with flip_byte(current, current.stat().st_size - 1):
            tests["modified_tag"] = [
                record(lambda: verify(current, public, 2, aes), "authentication_failed")
            ]
        with flip_byte(current, len(header)):
            tests["modified_signature"] = [
                record(lambda: verify(current, public, 2, aes), "invalid_signature")
            ]
        other = root / "other.sml"
        seal_archive(archive, other, 2, other_key, aes)
        assert verify(other, other_key.public_key(), 2, aes)["version"] == 2
        tests["other_publisher_key"] = [
            record(lambda: verify(other, public, 2, aes), "invalid_signature")
        ]
        tests["authenticated_rollback"] = [
            record(lambda: verify(old, public, 2, aes), "rollback") for _ in range(50)
        ]
        forged_meta = json.dumps({**manifest, "sha256": "0" * 64}, sort_keys=True).encode()
        forged_header = MAGIC + struct.pack(">I", len(forged_meta)) + forged_meta
        forged = root / "forged.sml"
        forged.write_bytes(forged_header + other_key.sign(forged_header))
        tests["replacement_hash_signed_by_wrong_key"] = [
            record(lambda: verify(forged, public, 2, aes), "invalid_signature")
        ]
        tests["wrong_decryption_key"] = [
            record(lambda: verify(current, public, 2, secrets.token_bytes(32)), "authentication_failed")
        ]
        with (root / "truncated.sml").open("wb") as output, current.open("rb") as source:
            output.write(source.read(offset + 32))
        tests["truncated_package"] = [
            record(lambda: verify(root / "truncated.sml", public, 2, aes), "size_mismatch")
        ]
        header_trials = [
            record(lambda: read_manifest(io.BytesIO(signed_header), public, 2), "accepted")["seconds"]
            for _ in range(100)
        ]
        print("Starting generation from authenticated checkpoint", flush=True)
        start = time.perf_counter()
        with verified_checkpoint(current, public, 2, aes, root) as (model_dir, _):
            answer = generate(model_dir, "What is 17 plus 25? Reply with just the number.", 16, device)
        if answer.rstrip(".!") != "42":
            raise AssertionError(f"Unexpected smoke-test response: {answer!r}")
        return {
            "checkpoint": "Qwen2.5-1.5B-Instruct",
            "artifact_bytes": current.stat().st_size,
            "archive_bytes": manifest["bytes"],
            "platform": platform.platform(),
            "device": device,
            "verified_generation": {"answer": answer, "seconds": time.perf_counter() - start},
            "signature_policy_median_ms": statistics.median(header_trials) * 1000,
            "signature_policy_trials": len(header_trials),
            "full_verification_median_s": statistics.median(
                row["seconds"] for row in tests["normal_full_checkpoint"]
            ),
            "results": tests,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    results = run(args.model, args.scratch, args.device)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
