"""Inject the scenario bundle into the HTML template to produce the artifact.

Keeps the visualization regenerable: edit cascade.template.html (real HTML) and
re-run; the 169 KB JSON is spliced in at the /*__DATA__*/ placeholder.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "viz" / "cascade.template.html"
DATA = ROOT / "out" / "scenarios.json"
OUT = ROOT / "viz" / "cascade.html"

PLACEHOLDER = "/*__DATA__*/{}"


def main() -> None:
    tpl = TEMPLATE.read_text()
    data = DATA.read_text().strip()
    if PLACEHOLDER not in tpl:
        raise SystemExit("placeholder /*__DATA__*/{} not found in template")
    html = tpl.replace(PLACEHOLDER, "/*__DATA__*/" + data, 1)
    OUT.write_text(html)
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT}  ({kb:.0f} KB)")


if __name__ == "__main__":
    main()
