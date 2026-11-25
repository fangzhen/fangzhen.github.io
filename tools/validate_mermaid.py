#!/usr/bin/env python3
"""
Mermaid Diagram Validator.
Extracts ```mermaid code blocks from markdown files and validates their syntax
using a single agent-browser session.
"""

import sys
import os
import re
import json
import subprocess
import tempfile

def extract_mermaid_blocks(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    pattern = r"```mermaid\n([\s\S]*?)```"
    matches = re.finditer(pattern, content)
    blocks = []
    for m in matches:
        start_line = content[:m.start()].count("\n") + 1
        blocks.append((start_line, m.group(1).strip()))
    return blocks

class MermaidValidator:
    def __init__(self):
        self.tmp_path = None
        self.started = False

    def start(self):
        html_content = """<!DOCTYPE html>
<html>
<head>
</head>
<body>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@12.3.0/dist/mermaid.esm.min.mjs';
        mermaid.initialize({ startOnLoad: false });
        window.parseMermaid = async function(text) {
            try {
                await mermaid.parse(text);
                return { success: true };
            } catch (err) {
                return { success: false, error: err.str || err.message || String(err) };
            }
        };
    </script>
</body>
</html>"""
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as tmp:
            tmp.write(html_content)
            self.tmp_path = tmp.name

        subprocess.run(["agent-browser", "open", f"file://{self.tmp_path}"], check=True, stdout=subprocess.DEVNULL)
        self.started = True
        subprocess.run(["agent-browser", "wait", "--fn", "typeof window.parseMermaid === 'function'"],
                       check=True, stdout=subprocess.DEVNULL)

    def validate(self, diagram_code):
        if not self.started:
            self.start()
        escaped_diagram = json.dumps(diagram_code)
        eval_script = f"window.parseMermaid({escaped_diagram})"
        result = subprocess.run(["agent-browser", "eval", eval_script], check=True, capture_output=True, text=True)
        return json.loads(result.stdout.strip())

    def close(self):
        if self.started:
            subprocess.run(["agent-browser", "close"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.started = False
        if self.tmp_path and os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)

def main():
    if len(sys.argv) < 2:
        print("Usage: tools/validate_mermaid.py <markdown_file_or_dir>...")
        sys.exit(1)

    files = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            for root, _, filenames in os.walk(arg):
                for f in filenames:
                    if f.endswith(".md"):
                        files.append(os.path.join(root, f))
        elif os.path.isfile(arg):
            files.append(arg)

    validator = MermaidValidator()
    has_error = False
    total_diagrams = 0

    try:
        for file_path in files:
            blocks = extract_mermaid_blocks(file_path)
            if not blocks:
                continue
            print(f"Checking {file_path} ({len(blocks)} diagrams)...")
            for line_num, code in blocks:
                total_diagrams += 1
                res = validator.validate(code)
                if res.get("success"):
                    print(f"  [PASS] Line {line_num}")
                else:
                    has_error = True
                    print(f"  [FAIL] Line {line_num}: {res.get('error')}")
    finally:
        validator.close()

    if total_diagrams == 0:
        print("No mermaid diagrams found.")
    elif has_error:
        print("\nValidation failed!")
        sys.exit(1)
    else:
        print(f"\nAll {total_diagrams} mermaid diagrams are valid!")

if __name__ == "__main__":
    main()
