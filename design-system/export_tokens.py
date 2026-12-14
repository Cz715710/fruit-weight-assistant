"""Export the shared DTCG design tokens as runtime CSS variables."""
import argparse
import json
from pathlib import Path


SOURCE = Path(__file__).with_name("tokens.json")
TARGET = SOURCE.parent.parent / "web" / "design-tokens.css"


def css_value(kind, value):
    if kind == "color":
        return value["hex"]
    if kind in {"dimension", "duration"}:
        return f"{value['value']}{value['unit']}"
    if kind == "fontFamily":
        return ", ".join(json.dumps(name) if " " in name else name for name in value)
    if kind == "cubicBezier":
        return f"cubic-bezier({', '.join(map(str, value))})"
    if kind in {"number", "fontWeight"}:
        return str(value)
    raise ValueError(f"Unsupported token type {kind}")


def declarations(group, prefix=(), inherited_type=None):
    kind = group.get("$type", inherited_type)
    if "$value" in group:
        yield f"  --fruit-{'-'.join(prefix)}: {css_value(kind, group['$value'])};"
        return
    for name, item in group.items():
        if not name.startswith("$"):
            yield from declarations(item, (*prefix, name), kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the exported CSS is up to date")
    args = parser.parse_args()
    tokens = json.loads(SOURCE.read_text(encoding="utf-8"))
    content = "\n".join([
        "/* Generated from design-system/tokens.json. */",
        ":root {", *declarations(tokens), "}", "",
    ])
    if args.check:
        if not TARGET.is_file() or TARGET.read_text(encoding="utf-8") != content:
            parser.exit(1, f"Regenerate {TARGET.name} from {SOURCE.name}.\n")
    else:
        TARGET.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
