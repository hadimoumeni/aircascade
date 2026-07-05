"""Inject the scenario bundle into the HTML template to produce the deployable page.

Wraps the template in a full HTML document with the JetBrains Mono webfont so the
built page matches the hadimoumeni.com design system when served (e.g. on Vercel).
Keeps the visualization regenerable: edit cascade.template.html and re-run; the
169 KB JSON is spliced in at the /*__DATA__*/ placeholder.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "viz" / "cascade.template.html"
DATA = ROOT / "out" / "scenarios.json"
OUT = ROOT / "viz" / "cascade.html"

PLACEHOLDER = "/*__DATA__*/{}"

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="A system-dynamics model of how one hub delay cascades across the real European flight network — pure-Python propagation engine.">
<meta name="color-scheme" content="dark">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600&display=swap" rel="stylesheet">
</head>
<body>
"""
TAIL = "\n</body>\n</html>\n"


def main() -> None:
    tpl = TEMPLATE.read_text()
    data = DATA.read_text().strip()
    if PLACEHOLDER not in tpl:
        raise SystemExit("placeholder /*__DATA__*/{} not found in template")
    body = tpl.replace(PLACEHOLDER, "/*__DATA__*/" + data, 1)
    OUT.write_text(HEAD + body + TAIL)
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT}  ({kb:.0f} KB)")


if __name__ == "__main__":
    main()
