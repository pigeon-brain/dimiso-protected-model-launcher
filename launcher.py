"""Sign, encrypt, verify, and launch a local Transformers safetensors checkpoint."""

import argparse
from contextlib import contextmanager
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import shutil
import struct
import tempfile
import zipfile

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


MAGIC = b"SML1"
CHUNK = 8 * 1024 * 1024
TAG_BYTES = 16
NONCE_BYTES = 12
SIGNATURE_BYTES = 64
MAX_MANIFEST_BYTES = 4096
ALLOWED_FILES = {
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "tokenizer.model", "spiece.model",
    "chat_template.jinja", "model.safetensors", "model.safetensors.index.json",
}


class Rejected(ValueError):
    """The package did not satisfy the trusted release policy."""


def positive_int(value):
    return type(value) is int and value > 0


def model_file(name):
    return name in ALLOWED_FILES or re.fullmatch(r"model-\d+-of-\d+\.safetensors", name)


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_aes_key(path):
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("Expected a 32-byte AES key")
    return key


def create_keys(directory):
    if directory.exists():
        raise FileExistsError(directory)
    directory.mkdir()
    signing_key = Ed25519PrivateKey.generate()
    (directory / "publisher-private.key").write_bytes(signing_key.private_bytes_raw())
    (directory / "publisher-public.key").write_bytes(signing_key.public_key().public_bytes_raw())
    (directory / "model-aes.key").write_bytes(secrets.token_bytes(32))


def make_archive(model_dir, archive):
    files = sorted(path for path in model_dir.iterdir() if model_file(path.name) and path.is_file())
    names = {path.name for path in files}
    if "config.json" not in names or not any(name.endswith(".safetensors") for name in names):
        raise ValueError("Expected a local model with config.json and safetensors weights")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as package:
        for path in files:
            package.write(path, arcname=path.name)


def seal_archive(archive, output, version, signing_key, aes_key):
    if not positive_int(version):
        raise ValueError("Release version must be a positive integer")
    manifest = json.dumps(
        {"version": version, "bytes": archive.stat().st_size, "sha256": digest_file(archive)},
        sort_keys=True, separators=(",", ":"),
    ).encode("ascii")
    header = MAGIC + struct.pack(">I", len(manifest)) + manifest
    nonce = secrets.token_bytes(NONCE_BYTES)
    cipher = Cipher(algorithms.AES(aes_key), modes.GCM(nonce)).encryptor()
    cipher.authenticate_additional_data(header)
    with archive.open("rb") as plain, output.open("xb") as sealed:
        sealed.write(header + signing_key.sign(header) + nonce)
        while block := plain.read(CHUNK):
            sealed.write(cipher.update(block))
        sealed.write(cipher.finalize())
        sealed.write(cipher.tag)


def pack(model_dir, output, version, signing_key, aes_key):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        archive = Path(directory) / "checkpoint.zip"
        make_archive(model_dir, archive)
        seal_archive(archive, output, version, signing_key, aes_key)


def read_manifest(source, public_key, minimum_version):
    prefix = source.read(8)
    if len(prefix) != 8 or prefix[:4] != MAGIC:
        raise Rejected("invalid_header")
    length = struct.unpack(">I", prefix[4:])[0]
    if not 0 < length <= MAX_MANIFEST_BYTES:
        raise Rejected("invalid_header")
    manifest = source.read(length)
    signature = source.read(SIGNATURE_BYTES)
    if len(manifest) != length or len(signature) != SIGNATURE_BYTES:
        raise Rejected("invalid_header")
    header = prefix + manifest
    try:
        public_key.verify(signature, header)
    except InvalidSignature as error:
        raise Rejected("invalid_signature") from error
    try:
        metadata = json.loads(manifest)
        if set(metadata) != {"version", "bytes", "sha256"}:
            raise ValueError
        if not positive_int(metadata["version"]) or not positive_int(metadata["bytes"]):
            raise ValueError
        if not re.fullmatch(r"[a-f0-9]{64}", metadata["sha256"]):
            raise ValueError
    except (TypeError, ValueError, KeyError) as error:
        raise Rejected("invalid_manifest") from error
    if metadata["version"] < minimum_version:
        raise Rejected("rollback")
    return header, metadata


def verify(package, public_key, minimum_version, aes_key, output=None):
    """Authenticate the whole package. Any output stream must remain private until success."""
    if not positive_int(minimum_version):
        raise ValueError("Minimum accepted version must be a positive integer")
    with package.open("rb") as stream:
        header, metadata = read_manifest(stream, public_key, minimum_version)
        nonce = stream.read(NONCE_BYTES)
        start = stream.tell()
        stream.seek(0, 2)
        if len(nonce) != NONCE_BYTES or stream.tell() - start != metadata["bytes"] + TAG_BYTES:
            raise Rejected("size_mismatch")
        stream.seek(-TAG_BYTES, 2)
        cipher = Cipher(algorithms.AES(aes_key), modes.GCM(nonce, stream.read(TAG_BYTES))).decryptor()
        cipher.authenticate_additional_data(header)
        stream.seek(start)
        remaining = metadata["bytes"]
        digest = hashlib.sha256()
        while remaining:
            block = stream.read(min(CHUNK, remaining))
            if not block:
                raise Rejected("size_mismatch")
            plain = cipher.update(block)
            digest.update(plain)
            if output is not None:
                output.write(plain)
            remaining -= len(block)
        try:
            cipher.finalize()
        except InvalidTag as error:
            raise Rejected("authentication_failed") from error
        if not hmac.compare_digest(digest.hexdigest(), metadata["sha256"]):
            raise Rejected("digest_mismatch")
        return metadata


@contextmanager
def verified_checkpoint(package, public_key, minimum_version, aes_key, scratch):
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        archive = root / "checkpoint.zip"
        with archive.open("xb") as output:
            metadata = verify(package, public_key, minimum_version, aes_key, output)
        model_dir = root / "model"
        model_dir.mkdir()
        with zipfile.ZipFile(archive) as verified:
            names = verified.namelist()
            if len(set(names)) != len(names) or any(not model_file(name) for name in names):
                raise Rejected("unexpected_checkpoint_file")
            for name in names:
                with verified.open(name) as source, (model_dir / name).open("xb") as output:
                    shutil.copyfileobj(source, output, CHUNK)
        archive.unlink()
        yield model_dir, metadata


def generate(model_dir, prompt, max_new_tokens, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype="auto",
    ).to(device).eval()
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(device)
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    answer = tokens[0, inputs.input_ids.shape[1]:]
    return tokenizer.decode(answer, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("keygen").add_argument("directory", type=Path)
    publisher = sub.add_parser("pack")
    publisher.add_argument("model_dir", type=Path)
    publisher.add_argument("package", type=Path)
    publisher.add_argument("--version", type=int, required=True)
    publisher.add_argument("--signing-key", type=Path, required=True)
    publisher.add_argument("--aes-key", type=Path, required=True)
    for command in ("verify", "run"):
        loader = sub.add_parser(command)
        loader.add_argument("package", type=Path)
        loader.add_argument("--publisher-key", type=Path, required=True)
        loader.add_argument("--aes-key", type=Path, required=True)
        loader.add_argument("--minimum-version", type=int, required=True)
        if command == "run":
            loader.add_argument("--scratch", type=Path, required=True)
            loader.add_argument("--prompt", required=True)
            loader.add_argument("--max-new-tokens", type=int, default=32)
            loader.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        if args.command == "keygen":
            create_keys(args.directory)
        elif args.command == "pack":
            private = Ed25519PrivateKey.from_private_bytes(args.signing_key.read_bytes())
            pack(args.model_dir, args.package, args.version, private, read_aes_key(args.aes_key))
        else:
            public = Ed25519PublicKey.from_public_bytes(args.publisher_key.read_bytes())
            key = read_aes_key(args.aes_key)
            if args.command == "verify":
                print(json.dumps(verify(args.package, public, args.minimum_version, key)))
            else:
                with verified_checkpoint(args.package, public, args.minimum_version, key, args.scratch) as (model, _):
                    print(generate(model, args.prompt, args.max_new_tokens, args.device))
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.exit(2, f"Rejected: {error}\n")


if __name__ == "__main__":
    main()
