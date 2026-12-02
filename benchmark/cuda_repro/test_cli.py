"""Run malformed-input checks against a compiled reproduction executable."""

import json
import subprocess
import sys


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "./repro"
    cases = [
        ["--n"],
        ["--repeats"],
        ["--mode"],
        ["--block"],
        ["--n", "abc"],
        ["--n", "4096garbage"],
        ["--n", "9999999999999999999999999999"],
        ["--n", ""],
        ["--n", "-1"],
        ["--n", "215"],
        ["--repeats", "0"],
        ["--mode", "3"],
        ["--mode", "-2"],
        ["--block", "32"],
        ["--unknown"],
        ["--spacing"],
        ["--spacing", "abc"],
        ["--spacing", "0"],
        ["--spacing", "-1"],
        ["--spacing", "inf"],
        ["--spacing", "nan"],
        ["--spacing", "1e30"],
        ["--spacing", "3.4028234e38"],
        ["--spacing", "1000"],
        ["--spacing", "201.8"],
        ["--n", "8193", "--validate"],
    ]
    for args in cases:
        result = subprocess.run([binary, *args], capture_output=True, text=True)
        print(json.dumps({
            "args": args,
            "exit_code": result.returncode,
            "stderr": result.stderr.strip(),
        }))
        if result.returncode != 2:
            raise SystemExit(f"Expected exit 2 for {args!r}; got {result.returncode}")


if __name__ == "__main__":
    main()
