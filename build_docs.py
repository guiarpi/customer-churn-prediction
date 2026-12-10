#!/usr/bin/env python3
"""Write README.md and FINDINGS.md from templates/ and results/summary.json.

    python build_docs.py           # write both documents
    python build_docs.py --check   # exit 1 if the committed documents differ from the results
                                   # or a claim in the templates is no longer supported

Never edit README.md or FINDINGS.md by hand: edit templates/*.md.j2 and re-run this script.
"""
import argparse
import sys

from churn import config, report, results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()

    summary = results.load()
    failed = report.claim_checks(summary)
    for claim in failed:
        print(f"UNSUPPORTED CLAIM: {claim}", file=sys.stderr)

    rendered = report.render_docs(summary)
    if args.check:
        stale = report.stale_docs(rendered)
        for doc, diff in stale.items():
            print(f"STALE: {doc} differs from what results/summary.json produces\n{diff}", file=sys.stderr)
        if not stale and not failed:
            print("Documents are up to date with results/summary.json; all claims supported.")
        return 1 if (stale or failed) else 0

    if failed:
        print("Not writing: fix the templates or the analysis first.", file=sys.stderr)
        return 1
    for doc, text in rendered.items():
        (config.ROOT / doc).write_text(text)
        print(f"Wrote {doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
