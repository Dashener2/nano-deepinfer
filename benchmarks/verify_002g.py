"""Check the frozen 002G archive only. Use verify_002h for execution acceptance."""
import hashlib
import json
from pathlib import Path

ROOT = Path("docs/new_job/chunked_prefill")
# Normalized LF digests from e8ee8ff. The archive lacks delivery timestamps,
# so even a matching digest cannot establish the original timing claims.
ARCHIVE = {
    "matrix-formal.json": "14aef449b800095044242a86f6fff36829ebd928a427f2db255d651c62cdc2d0",
    "matrix.json": "f60e74eea3be88003bd306323f5d4828f5047d337f086d04e5ca10fe7ef514eb",
    "check-after2.json": "e4377dade71deaf6a874a8368d5ec623e63e9725e8200b5cc4721f75f1d43c62",
}


def main():
    for suffix, digest in ARCHIVE.items():
        raw = (ROOT / ("bench-002g-" + suffix)).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"changed 002G archive: {suffix}")
        json.loads(raw)
    print("002G archive intact. No timing or execution certification. Run benchmarks.verify_002h.")


if __name__ == "__main__":
    main()
