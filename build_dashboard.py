#!/usr/bin/env python3
"""Write the retention dashboard, docs/index.html (served by GitHub Pages).

    python build_dashboard.py           # write docs/index.html
    python build_dashboard.py --check   # exit 1 if the committed page differs from a fresh build

Needs results/summary.json and data/processed/ (run notebooks 01 to 05 first). The page is
self-contained: no CDN, no external requests, no customer IDs. Never edit it by hand: edit
templates/dashboard.html.j2 and re-run this script.
"""
import argparse
import sys

from churn import config, dashboard, report, results

OUTPUT = config.ROOT / "docs" / "index.html"


def render() -> str:
    s = results.load()
    env = report.environment()
    return env.get_template("dashboard.html.j2").render(
        s=s, cfg=report.assumptions(), a=report.assumptions(), payload=dashboard.build_payload(s))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    html = render()
    if args.check:
        current = OUTPUT.read_text() if OUTPUT.exists() else ""
        if current != html:
            print(f"STALE: {OUTPUT.relative_to(config.ROOT)} differs from a fresh build", file=sys.stderr)
            return 1
        print("Dashboard is up to date.")
        return 0
    OUTPUT.write_text(html)
    print(f"Wrote {OUTPUT.relative_to(config.ROOT)} ({len(html) / 1024:,.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
