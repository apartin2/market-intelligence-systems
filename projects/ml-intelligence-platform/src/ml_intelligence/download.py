from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a public dataset and record provenance.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(args.url, output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".provenance.json").write_text(json.dumps({"url": args.url, "sha256": digest}, indent=2))
    print(f"Downloaded {output} (sha256: {digest})")


if __name__ == "__main__":
    main()
