#!/usr/bin/env python3
"""Refresh the OpenRouter model list in index.html from OpenRouter's public model catalog.

Rewrites two generated blocks in index.html:
  * the <option>s of the OpenRouter model dropdown   (between OPENROUTER_MODELS:START/END)
  * OPENROUTER_MODEL_INFO: image support + price per model (between OPENROUTER_MODEL_INFO:START/END)
and prints a Markdown summary of what changed (used as the pull request body).

Usage:
  python3 scripts/refresh_openrouter_models.py                 # fetch the live catalog
  python3 scripts/refresh_openrouter_models.py --catalog f.json  # use a saved catalog (testing)

Runs quarterly via .github/workflows/refresh-openrouter-models.yml. Standard library only.
"""
import argparse
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

CATALOG_URL = "https://openrouter.ai/api/v1/models"
INDEX = Path(__file__).resolve().parent.parent / "index.html"

# (group label, id prefixes, models per prefix, extra exclusion pattern for this group)
GROUPS = [
    ("OpenAI", ["openai/"], 4, r"-pro$"),          # "-pro" tiers cost many times more per token
    ("Anthropic", ["anthropic/"], 4, None),
    ("Google", ["google/"], 4, None),
    ("Meta Llama", ["meta-llama/"], 3, None),
    ("Mistral", ["mistralai/"], 3, None),
    ("DeepSeek", ["deepseek/"], 3, None),
    ("Other Providers", ["qwen/", "x-ai/", "moonshotai/", "z-ai/", "cohere/", "microsoft/"], 2, None),
]
FREE_COUNT = 6
FREE_PROVIDERS = ("google/", "meta-llama/", "mistralai/", "deepseek/", "qwen/", "nvidia/", "openai/",
                  "microsoft/", "moonshotai/", "z-ai/")

# Specialty variants that don't suit survey-response generation
EXCLUDE = re.compile(
    r"guard|embed|code|coder|devstral|legal|vision|omni|audio|image|tts|realtime|search|-exp\b|-exp-|"
    r"preview|multi-agent|toolcall|deep-research|moderation", re.I)
DATED_SNAPSHOT = re.compile(r"-(\d{4}|\d{8}|\d{4}-\d{2}-\d{2})$")

HTML_START = "<!-- OPENROUTER_MODELS:START"
HTML_END = "<!-- OPENROUTER_MODELS:END -->"
JS_START = "// OPENROUTER_MODEL_INFO:START"
JS_END = "// OPENROUTER_MODEL_INFO:END"


def load_catalog(path):
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    req = urllib.request.Request(CATALOG_URL, headers={"User-Agent": "SEDG model-list refresh"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["data"]


def is_text_model(m):
    arch = m.get("architecture") or {}
    return "text" in (arch.get("input_modalities") or []) and (arch.get("output_modalities") or []) == ["text"]


def pick(catalog):
    ids = {m["id"] for m in catalog}

    def usable(m, extra=None):
        mid = m["id"]
        base = mid[:-len(":free")] if mid.endswith(":free") else mid
        if ":" in base or not is_text_model(m) or EXCLUDE.search(base):
            return False
        if extra and re.search(extra, base):
            return False
        # Skip dated snapshots when the undated alias exists (e.g. deepseek-v4.1-flash-1017)
        snap = DATED_SNAPSHOT.search(base)
        if snap and base[:snap.start()] in ids:
            return False
        return True

    newest = lambda ms: sorted(ms, key=lambda m: (-m.get("created", 0), m["id"]))

    groups = []
    free = newest([m for m in catalog if m["id"].endswith(":free") and m["id"].startswith(FREE_PROVIDERS) and usable(m)])
    groups.append(("Free Models", free[:FREE_COUNT]))
    for label, prefixes, per_prefix, extra in GROUPS:
        chosen = []
        for prefix in prefixes:
            ms = [m for m in catalog if m["id"].startswith(prefix) and not m["id"].endswith(":free") and usable(m, extra)]
            chosen += newest(ms)[:per_prefix]
        groups.append((label, chosen))
    return groups


def display_name(m):
    name = re.sub(r"^[^:]+:\s*", "", m.get("name") or m["id"])   # "OpenAI: GPT-6" -> "GPT-6"
    name = re.sub(r"\s+", " ", name).strip()
    if m["id"].endswith(":free") and "free" not in name.lower():
        name += " (Free)"
    return name


def model_info(m):
    pricing = m.get("pricing") or {}
    per_million = lambda v: round(float(v or 0) * 1_000_000, 4)
    inputs = (m.get("architecture") or {}).get("input_modalities") or []
    info = {
        "capability": "multimodal" if "image" in inputs else "text",
        "in": per_million(pricing.get("prompt")),
        "out": per_million(pricing.get("completion")),
    }
    # SEDG only sends {AudioN} / {VideoN} files to models that list these inputs
    if "audio" in inputs:
        info["audio"] = True
    if "video" in inputs:
        info["video"] = True
    return info


def replace_block(text, start_marker, end_marker, new_inner):
    start = text.index(start_marker)
    start_line_end = text.index("\n", start) + 1
    end = text.index(end_marker, start_line_end)
    end_line_start = text.rfind("\n", 0, end) + 1
    return text[:start_line_end] + new_inner + text[end_line_start:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", help="use a saved catalog JSON instead of fetching")
    args = parser.parse_args()

    catalog = load_catalog(args.catalog)
    groups = pick(catalog)
    text = INDEX.read_text(encoding="utf-8")

    previous = set(re.findall(r'<option value="([^"]+)"',
                              text[text.index(HTML_START):text.index(HTML_END)]))

    ind = "          "
    options = []
    for label, models in groups:
        if not models:
            continue
        options.append(f'{ind}<optgroup label="— {html.escape(label)} —">')
        options += [f'{ind}  <option value="{html.escape(m["id"])}">{html.escape(display_name(m))}</option>' for m in models]
        options.append(f"{ind}</optgroup>")
    text = replace_block(text, HTML_START, HTML_END, "\n".join(options) + "\n")

    chosen = [m for _, models in groups for m in models]
    info = {m["id"]: model_info(m) for m in sorted(chosen, key=lambda m: m["id"])}
    info_lines = ",\n".join(f'      {json.dumps(mid)}: {json.dumps(v)}' for mid, v in info.items())
    text = replace_block(text, JS_START, JS_END, "    const OPENROUTER_MODEL_INFO = {\n" + info_lines + "\n    };\n")

    INDEX.write_text(text, encoding="utf-8")

    current = {m["id"] for m in chosen}
    added, removed = sorted(current - previous), sorted(previous - current)
    print("## OpenRouter model list refresh\n")
    print(f"Source: {CATALOG_URL} ({len(catalog)} models in catalog). {len(current)} models selected.\n")
    for label, models in groups:
        print(f"**{label}:** " + (", ".join(f"`{m['id']}`" for m in models) or "_none_"))
    print("\n**Added:** " + (", ".join(f"`{i}`" for i in added) or "_none_"))
    print("\n**Removed:** " + (", ".join(f"`{i}`" for i in removed) or "_none_"))
    print("\nPlease check the list on the pilot site before merging.")


if __name__ == "__main__":
    sys.exit(main())
