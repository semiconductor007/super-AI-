"""Check that mixed-source indexing cannot decode a protected record."""
import argparse
import json
from pathlib import Path

import data_inventory


def main(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    mixed = output / "synthetic_mixed.json"
    mixed.write_text('''{
  "videos": [
    {
      "video_id": "allowed",
      "value": 1
    },
    {
      "video_id": "protected",
      "label": INVALID_JSON_MUST_NOT_BE_DECODED
    }
  ]
}
''', encoding="utf-8")
    rows = data_inventory.allowed_records(mixed, {"allowed"}, {"protected"}, {"allowed", "protected"})
    assert rows == {"allowed": {"video_id": "allowed", "value": 1}}
    checks = ["Protected malformed payload is never JSON-decoded"]
    for name, request in (("protected", {"protected"}), ("unknown", {"unknown"})):
        try:
            data_inventory.allowed_records(output / "absent.json", request, {"protected"}, {"allowed", "protected"})
        except ValueError:
            checks.append(name + " ID refused before file open")
        else:
            raise AssertionError(name)
    try:
        data_inventory.allowed_records(mixed, {"allowed"}, {"protected"}, {"allowed", "protected", "missing"})
    except ValueError:
        checks.append("Incomplete record framing refused")
    else:
        raise AssertionError("Missing ID was silently accepted")
    result = dict(status="passed", checks=checks, script_sha256=data_inventory.sha(__file__),
                  inventory_script_sha256=data_inventory.sha(data_inventory.__file__))
    data_inventory.save(output / "receipt.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    main(parser.parse_args().output)
