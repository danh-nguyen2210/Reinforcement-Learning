#!/usr/bin/env python3
"""Generate a clean, cell-by-cell Markdown unified diff between two .ipynb notebooks."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path


def _cell_lines(cell: dict) -> list[str]:
    source = cell.get("source", [])
    text = "".join(source) if isinstance(source, list) else str(source)
    return text.splitlines()


def _short_header(lines: list[str]) -> str:
    for line in lines:
        stripped = line.strip()
        if stripped:
            return stripped[:72].replace("|", "\\|").replace("`", "'")
    return "(empty)"


def build_diff_markdown(old_path: Path, new_path: Path, title: str | None) -> str:
    old_nb = json.loads(old_path.read_text(encoding="utf-8"))
    new_nb = json.loads(new_path.read_text(encoding="utf-8"))

    old_cells = old_nb.get("cells", [])
    new_cells = new_nb.get("cells", [])
    max_cells = max(len(old_cells), len(new_cells))

    changed_entries: list[dict] = []
    total_adds = 0
    total_dels = 0
    code_adds = 0

    for idx in range(max_cells):
        c_old = old_cells[idx] if idx < len(old_cells) else None
        c_new = new_cells[idx] if idx < len(new_cells) else None
        old_type = c_old.get("cell_type", "missing") if c_old else "missing"
        new_type = c_new.get("cell_type", "missing") if c_new else "missing"

        lines_old = _cell_lines(c_old) if c_old else []
        lines_new = _cell_lines(c_new) if c_new else []

        if old_type == new_type and lines_old == lines_new:
            continue

        diff_lines = list(
            difflib.unified_diff(
                lines_old,
                lines_new,
                fromfile=f"old/cell_{idx}",
                tofile=f"new/cell_{idx}",
                n=3,
                lineterm="",
            )
        )
        adds = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        dels = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        total_adds += adds
        total_dels += dels
        cell_type = new_type if new_type != "missing" else old_type
        if cell_type == "code":
            code_adds += adds

        changed_entries.append(
            {
                "idx": idx,
                "old_type": old_type,
                "new_type": new_type,
                "cell_type": cell_type,
                "adds": adds,
                "dels": dels,
                "header": _short_header(lines_new or lines_old),
                "diff_lines": diff_lines,
            }
        )

    heading = title or f"Diff: `{old_path.name}` → `{new_path.name}`"
    out: list[str] = [
        f"# {heading}",
        "",
        f"- **Bản cũ:** `{old_path.as_posix()}` ({len(old_cells)} cells)",
        f"- **Bản mới:** `{new_path.as_posix()}` ({len(new_cells)} cells)",
        f"- **Tổng thay đổi:** **{len(changed_entries)} cell** (`+{total_adds}` / `-{total_dels}` dòng)",
    ]

    if code_adds > 60:
        out.append(
            f"- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+{code_adds}` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**."
        )

    out.append("")

    if not changed_entries:
        out.append("Không có sự khác biệt nào về nội dung cell giữa hai notebook.")
        out.append("")
        return "\n".join(out)

    out.extend(
        [
            "## Tóm tắt các cell thay đổi",
            "",
            "| Cell | Loại | Thêm / Xóa | Dòng mở đầu |",
            "| :---: | :---: | :---: | :--- |",
        ]
    )
    for entry in changed_entries:
        type_label = (
            entry["new_type"]
            if entry["old_type"] == entry["new_type"]
            else f"{entry['old_type']}→{entry['new_type']}"
        )
        out.append(
            f"| `Cell {entry['idx']}` | `{type_label}` | `+{entry['adds']} / -{entry['dels']}` | `{entry['header']}` |"
        )

    out.append("")
    for entry in changed_entries:
        type_label = (
            entry["new_type"]
            if entry["old_type"] == entry["new_type"]
            else f"{entry['old_type']}→{entry['new_type']}"
        )
        out.append(
            f"## Cell {entry['idx']} (`{type_label}`) — `+{entry['adds']} / -{entry['dels']}`"
        )
        out.append("")
        if entry["diff_lines"]:
            out.append("```diff")
            out.extend(entry["diff_lines"])
            out.append("```")
        else:
            out.append("_Chỉ thay đổi loại cell hoặc khoảng trắng cuối dòng._")
        out.append("")

    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean Markdown diff for Jupyter notebooks.")
    parser.add_argument("old_ipynb", type=Path, help="Path to previous notebook version")
    parser.add_argument("new_ipynb", type=Path, help="Path to new notebook version")
    parser.add_argument("output_md", type=Path, help="Output Markdown diff path")
    parser.add_argument("--title", type=str, default=None, help="Optional document title")
    args = parser.parse_args()

    md = build_diff_markdown(args.old_ipynb, args.new_ipynb, args.title)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(f"Wrote clean notebook diff -> {args.output_md}")


if __name__ == "__main__":
    main()
