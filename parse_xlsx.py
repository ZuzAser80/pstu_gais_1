#!/usr/bin/env python3
"""Parse RMSD xlsx workbook into CSVs.

Extracts all sheets into:
- data/rmsd_extracted/raw/<sheet>.csv          : faithful raw dump (all cells)
- data/rmsd_extracted/normalized/<sheet>.csv   : parsed table (region keyed by name + columns)
- data/rmsd_extracted/all_values_long.csv       : long format (sheet, indicator, region, column, value)
- data/rmsd_extracted/coefficients_long.csv     : computed YoY coefficients from numeric year columns
- data/rmsd_extracted/sheets_index.csv          : sheet index / metadata

Uses only stdlib (xlsx is a zip of XML). Keys by region name.
"""
from __future__ import annotations

import csv
import math
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}

YEAR_RE = re.compile(r"^(19\d{2}|20\d{2})(?:\s*г\.?)?$")
PERIOD_RE = re.compile(r"^(19\d{2}|20\d{2})\s*[-–—]\s*(19\d{2}|20\d{2})$")


def col_letters(ref: str) -> str:
    m = re.match(r"([A-Z]+)", ref or "")
    return m.group(1) if m else ""


def col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n


def parse_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    text = str(value).strip().replace("\u2212", "-").replace("\u00a0", " ").strip()
    if not text or text.lower() in {"na", "n/a", "none", "null", "-", "–", "—", "…", "...", "x", "х"}:
        return None
    # handle "6,2 – умеренный..." type text (not a number)
    # percent
    pct = text.endswith("%")
    text = text.replace("%", "")
    # spaces as thousand separators
    cleaned = text.replace(" ", "").replace(",", ".")
    # scientific notation like 6.2151002564711844E-2 is fine for float()
    try:
        num = float(cleaned)
    except ValueError:
        return None
    return num / 100.0 if pct else num


def is_year_header(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    return bool(YEAR_RE.match(s))


def is_period_header(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    return bool(PERIOD_RE.match(s))


def normalize_header(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def sanitize_filename(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        name = "sheet"
    return name[:120]


def load_shared_strings(z: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
    shared = []
    for si in sst.findall(".//m:si", NS):
        texts = [(t.text or "") for t in si.findall(".//m:t", NS)]
        shared.append("".join(texts))
    return shared


def cell_value(c: ET.Element, shared: list[str]) -> Any:
    t = c.attrib.get("t")
    v = c.find("m:v", NS)
    is_el = c.find("m:is", NS)
    if t == "s" and v is not None and v.text is not None:
        idx = int(v.text)
        return shared[idx] if idx < len(shared) else v.text
    if t == "inlineStr" and is_el is not None:
        return "".join((x.text or "") for x in is_el.findall(".//m:t", NS))
    if t == "b" and v is not None:
        return v.text == "1"
    if v is not None:
        return v.text
    # sometimes inlineStr without t attr
    if is_el is not None:
        return "".join((x.text or "") for x in is_el.findall(".//m:t", NS))
    return None


def read_sheet_rows(z: zipfile.ZipFile, target: str, shared: list[str]) -> list[dict[str, Any]]:
    ws = ET.fromstring(z.read(target))
    rows = []
    for row in ws.findall(".//m:sheetData/m:row", NS):
        rnum = int(row.attrib.get("r", "0"))
        cells: dict[str, Any] = {}
        for c in row.findall("m:c", NS):
            ref = c.attrib.get("r", "")
            col = col_letters(ref)
            if not col:
                continue
            val = cell_value(c, shared)
            cells[col] = val
        if cells:
            rows.append({"_row": rnum, **cells})
    return rows


def get_sheet_targets(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    sheets = []
    for sh in wb.findall(".//m:sheet", NS):
        name = sh.attrib.get("name", "")
        rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        sheets.append((name, rid))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    relmap = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
    result = []
    for name, rid in sheets:
        target = relmap.get(rid, "")
        if not target:
            continue
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        result.append((name, target))
    return result


def all_columns(rows: list[dict[str, Any]]) -> list[str]:
    cols = set()
    for r in rows:
        for k in r:
            if k != "_row":
                cols.add(k)
    return sorted(cols, key=col_index)


def row_is_empty(row: dict[str, Any]) -> bool:
    for k, v in row.items():
        if k == "_row":
            continue
        if v is not None and str(v).strip() != "":
            return False
    return True


def detect_indicator_title(rows: list[dict[str, Any]]) -> str:
    # first non-empty A value in first ~5 rows, prefer row 1
    for r in rows[:6]:
        a = r.get("A")
        if a is not None and str(a).strip():
            return str(a).strip()
    # fallback: any first cell
    for r in rows[:6]:
        for k, v in r.items():
            if k == "_row":
                continue
            if v is not None and str(v).strip():
                return str(v).strip()
    return ""


def detect_header_rows(rows: list[dict[str, Any]]) -> list[int]:
    # rows that contain year-like or period-like headers
    header_row_indices = []
    for i, r in enumerate(rows):
        year_count = 0
        period_count = 0
        for k, v in r.items():
            if k == "_row":
                continue
            if is_year_header(v):
                year_count += 1
            elif is_period_header(v):
                period_count += 1
        if year_count >= 2 or period_count >= 2 or (year_count >= 1 and period_count >= 1):
            header_row_indices.append(i)
    return header_row_indices


def build_column_headers(rows: list[dict[str, Any]], header_row_indices: list[int], cols: list[str]) -> dict[str, str]:
    """Build a header name for each column using detected header rows and row above/below context."""
    headers: dict[str, str] = {}
    if not header_row_indices:
        # fallback: use first row as header
        if rows:
            for c in cols:
                v = rows[0].get(c)
                headers[c] = normalize_header(v) if v is not None else c
        return headers

    # Use all header rows (sometimes there are two: years row and maybe a group row above)
    # Also look at the row immediately before the first header row for group labels
    context_rows = []
    first = header_row_indices[0]
    if first > 0:
        context_rows.append(rows[first - 1])
    for idx in header_row_indices:
        context_rows.append(rows[idx])
    # also include row after if it contains subheaders (rare)
    last = header_row_indices[-1]
    if last + 1 < len(rows):
        nxt = rows[last + 1]
        # if next row has many non-numeric short labels and is not a data row (no region-like long text in A with numbers)
        # heuristically skip; safer not to add

    for c in cols:
        parts = []
        for r in context_rows:
            v = r.get(c)
            if v is None:
                continue
            s = normalize_header(v)
            if not s:
                continue
            # avoid duplicating the same value
            if not parts or parts[-1] != s:
                parts.append(s)
        if parts:
            # prefer the most specific (last) but include group if different
            if len(parts) == 1:
                headers[c] = parts[0]
            else:
                # if last looks like a year/period, keep group + year
                last_part = parts[-1]
                prev = [p for p in parts[:-1] if p != last_part]
                if prev:
                    # keep only the nearest group label
                    headers[c] = f"{prev[-1]} | {last_part}"
                else:
                    headers[c] = last_part
        else:
            headers[c] = ""
    return headers


def detect_name_columns(rows: list[dict[str, Any]], cols: list[str], header_row_indices: list[int]) -> list[str]:
    """Find columns that act as region-name keys (column A plus any column that repeats region names)."""
    # collect A values from data rows
    data_start = (max(header_row_indices) + 1) if header_row_indices else 1
    a_names = set()
    for r in rows[data_start:]:
        a = r.get("A")
        if a is None:
            continue
        s = str(a).strip()
        if s and not s.startswith(("1)", "2)", "3)", "*", "(", "Примеч")) and len(s) > 1:
            # exclude pure numbers
            if parse_number(s) is None:
                a_names.add(s)
    if not a_names:
        return ["A"] if "A" in cols else []

    name_cols = ["A"] if "A" in cols else []
    for c in cols:
        if c == "A":
            continue
        # check overlap with A names
        matches = 0
        nonempty = 0
        for r in rows[data_start:]:
            v = r.get(c)
            if v is None or str(v).strip() == "":
                continue
            s = str(v).strip()
            nonempty += 1
            if s in a_names:
                matches += 1
        if nonempty >= 3 and matches >= max(3, nonempty * 0.5):
            name_cols.append(c)
    return name_cols


def is_footnote_or_note(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    if re.match(r"^\d+\)", s):
        return True
    if s.startswith("*") or s.startswith("Примеч") or s.startswith("Note"):
        return True
    # very long text that looks like a note (and no numbers in other columns) - handled by caller
    return False


def split_blocks(cols: list[str], name_cols: list[str]) -> list[tuple[str, list[str]]]:
    """Split columns into blocks, each starting with a name column."""
    if not name_cols:
        return [("", cols)]
    name_set = set(name_cols)
    blocks = []
    current_name = None
    current_cols = []
    for c in cols:
        if c in name_set:
            if current_name is not None or current_cols:
                blocks.append((current_name or "", current_cols))
            current_name = c
            current_cols = []
        else:
            if current_name is not None:
                current_cols.append(c)
            else:
                # columns before first name col
                current_cols.append(c)
    if current_name is not None or current_cols:
        blocks.append((current_name or "", current_cols))
    # drop empty leading block with no name
    if blocks and blocks[0][0] == "" and not blocks[0][1]:
        blocks = blocks[1:]
    # If first block has no name but has cols, keep it (unusual)
    return blocks


def extract_sheet(sheet_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    cols = all_columns(rows)
    indicator = detect_indicator_title(rows)
    header_row_indices = detect_header_rows(rows)
    headers = build_column_headers(rows, header_row_indices, cols)
    name_cols = detect_name_columns(rows, cols, header_row_indices)
    blocks = split_blocks(cols, name_cols)

    data_start = (max(header_row_indices) + 1) if header_row_indices else 0
    # if no header rows detected, try to find first row that looks like data (has region name in A)
    if not header_row_indices:
        for i, r in enumerate(rows):
            a = r.get("A")
            if a and str(a).strip() and parse_number(str(a).strip()) is None:
                # maybe header or data; assume row 0 is title, row 1 header, rest data
                pass
        data_start = 2 if len(rows) > 2 else 1

    # collect data rows
    data_rows = []
    for r in rows[data_start:]:
        if row_is_empty(r):
            continue
        # skip footnotes
        a = r.get("A")
        a_text = str(a).strip() if a is not None else ""
        # skip if it's a pure footnote row (only A filled with note-like text and no other values)
        non_a = {k: v for k, v in r.items() if k not in ("_row", "A") and v is not None and str(v).strip() != ""}
        if is_footnote_or_note(a_text) and not non_a:
            continue
        # skip title-like rows (row 1)
        if r.get("_row", 999) <= 1:
            continue
        data_rows.append(r)

    return {
        "sheet_name": sheet_name,
        "indicator": indicator,
        "cols": cols,
        "headers": headers,
        "header_row_indices": header_row_indices,
        "name_cols": name_cols,
        "blocks": blocks,
        "rows": rows,
        "data_rows": data_rows,
    }


def write_raw_csv(path: Path, info: dict[str, Any]) -> None:
    cols = info["cols"]
    fieldnames = ["_row"] + cols
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in info["rows"]:
            out = {"_row": r.get("_row", "")}
            for c in cols:
                v = r.get(c)
                out[c] = "" if v is None else str(v)
            w.writerow(out)


def write_normalized_csv(path: Path, info: dict[str, Any]) -> int:
    """Write a wide CSV keyed by region name. Returns number of data rows written."""
    headers = info["headers"]
    cols = info["cols"]
    name_cols = info["name_cols"] or ["A"]
    blocks = info["blocks"]

    # Build fieldnames: region_name + for each block's data columns a header
    # To avoid collisions, prefix with block name column if multiple blocks
    fieldnames = ["region_name"]
    col_to_field: dict[tuple[str, str], str] = {}  # (name_col, data_col) -> fieldname
    multi = len([b for b in blocks if b[0]]) > 1

    for name_col, data_cols in blocks:
        block_label = ""
        if multi and name_col:
            # try to find a group label for this block from headers
            block_label = ""
        for c in data_cols:
            h = headers.get(c, "") or c
            if multi and name_col and name_col != "A":
                # qualify with block name col position
                fname = f"{h}" if h else c
                # avoid collision
                base = fname
                n = 2
                while fname in fieldnames:
                    fname = f"{base} ({name_col})" if n == 2 else f"{base} ({name_col}:{n})"
                    n += 1
            else:
                fname = h if h else c
                base = fname
                n = 2
                while fname in fieldnames:
                    fname = f"{base}_{n}"
                    n += 1
            col_to_field[(name_col, c)] = fname
            fieldnames.append(fname)

    # collect then merge by region_name (preserve order)
    merged: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for r in info["data_rows"]:
        for name_col, data_cols in blocks:
            name_val = r.get(name_col)
            if name_val is None or str(name_val).strip() == "":
                if name_col != "A":
                    continue
                name_val = r.get("A")
            if name_val is None or str(name_val).strip() == "":
                continue
            name_text = str(name_val).strip()
            if is_footnote_or_note(name_text) and not any(r.get(c) is not None and str(r.get(c)).strip() != "" for c in data_cols):
                continue
            out = {"region_name": name_text}
            has_any = False
            for c in data_cols:
                fname = col_to_field.get((name_col, c))
                if not fname:
                    continue
                v = r.get(c)
                if v is None:
                    out[fname] = ""
                else:
                    out[fname] = str(v)
                    if str(v).strip() != "":
                        has_any = True
            if not has_any and len(name_text) > 120:
                continue
            if name_text not in merged:
                merged[name_text] = {fn: "" for fn in fieldnames}
                merged[name_text]["region_name"] = name_text
                order.append(name_text)
            # merge: fill empty fields, don't overwrite non-empty
            for k, v in out.items():
                if k == "region_name":
                    continue
                if v != "" and merged[name_text].get(k, "") == "":
                    merged[name_text][k] = v
                elif v != "" and merged[name_text].get(k, "") != "" and merged[name_text].get(k) != v:
                    # conflict: keep first, but also store with suffix? keep first.
                    pass

    rows_written = 0
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for name_text in order:
            w.writerow(merged[name_text])
            rows_written += 1
    return rows_written


def iter_long_rows(info: dict[str, Any]):
    headers = info["headers"]
    name_cols = info["name_cols"] or ["A"]
    blocks = info["blocks"]
    indicator = info["indicator"]
    sheet = info["sheet_name"]
    for r in info["data_rows"]:
        for name_col, data_cols in blocks:
            name_val = r.get(name_col)
            if name_val is None or str(name_val).strip() == "":
                if name_col != "A":
                    continue
                name_val = r.get("A")
            if name_val is None or str(name_val).strip() == "":
                continue
            region = str(name_val).strip()
            if is_footnote_or_note(region):
                has_data = any(r.get(c) is not None and str(r.get(c)).strip() != "" for c in data_cols)
                if not has_data:
                    continue
            for c in data_cols:
                v = r.get(c)
                if v is None or str(v).strip() == "":
                    continue
                header = headers.get(c, "") or c
                num = parse_number(v)
                yield {
                    "sheet": sheet,
                    "indicator": indicator,
                    "region_name": region,
                    "block_name_col": name_col,
                    "column": c,
                    "header": header,
                    "value_raw": str(v),
                    "value_num": "" if num is None else repr(num) if not isinstance(num, float) else format(num, ".12g"),
                    "is_year": str(is_year_header(header)),
                    "is_period": str(is_period_header(header) or (" - " in header) or ("|" in header and is_period_header(header.split("|")[-1].strip()))),
                }


def compute_coefficients_from_years(info: dict[str, Any]):
    """Compute YoY coefficients from numeric year columns per region."""
    headers = info["headers"]
    name_cols = info["name_cols"] or ["A"]
    blocks = info["blocks"]
    indicator = info["indicator"]
    sheet = info["sheet_name"]

    for r in info["data_rows"]:
        for name_col, data_cols in blocks:
            name_val = r.get(name_col)
            if name_val is None or str(name_val).strip() == "":
                if name_col != "A":
                    continue
                name_val = r.get("A")
            if name_val is None or str(name_val).strip() == "":
                continue
            region = str(name_val).strip()
            # collect year values in order
            year_values: list[tuple[int, float, str]] = []  # (year, value, col)
            for c in data_cols:
                h = headers.get(c, "") or ""
                # header might be "group | 2010" or just "2010"
                h_clean = h.split("|")[-1].strip() if "|" in h else h.strip()
                if not is_year_header(h_clean):
                    continue
                year_m = YEAR_RE.match(h_clean)
                if not year_m:
                    continue
                year = int(year_m.group(1))
                v = r.get(c)
                num = parse_number(v)
                if num is None:
                    continue
                year_values.append((year, num, c))
            # sort by year
            year_values.sort(key=lambda x: x[0])
            # dedupe by year keeping first
            seen_years = set()
            uniq = []
            for yv in year_values:
                if yv[0] in seen_years:
                    continue
                seen_years.add(yv[0])
                uniq.append(yv)
            for i in range(1, len(uniq)):
                y_prev, v_prev, _ = uniq[i - 1]
                y_cur, v_cur, _ = uniq[i]
                if v_prev == 0:
                    coeff = None
                else:
                    coeff = (v_cur - v_prev) / v_prev
                yield {
                    "sheet": sheet,
                    "indicator": indicator,
                    "region_name": region,
                    "period": f"{y_prev}-{y_cur}",
                    "year_from": str(y_prev),
                    "year_to": str(y_cur),
                    "value_from": format(v_prev, ".12g"),
                    "value_to": format(v_cur, ".12g"),
                    "coefficient_yoy": "" if coeff is None else format(coeff, ".12g"),
                    "coeff_kind": "yoy_growth_rate",
                }


def main(argv: list[str]) -> int:
    xlsx_path = Path(argv[1]) if len(argv) > 1 else Path("RMSD данные (1) (1).xlsx")
    out_dir = Path(argv[2]) if len(argv) > 2 else Path("data/rmsd_extracted")
    raw_dir = out_dir / "raw"
    norm_dir = out_dir / "normalized"
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    if not xlsx_path.exists():
        print(f"ERROR: file not found: {xlsx_path}", file=sys.stderr)
        return 2

    print(f"Opening: {xlsx_path}")
    with zipfile.ZipFile(xlsx_path) as z:
        shared = load_shared_strings(z)
        sheet_targets = get_sheet_targets(z)
        print(f"Sheets: {len(sheet_targets)}")

        index_rows = []
        long_rows = []
        coeff_rows = []

        for sheet_name, target in sheet_targets:
            if target not in z.namelist():
                print(f"  SKIP (missing target): {sheet_name} -> {target}")
                index_rows.append({
                    "sheet": sheet_name, "target": target, "status": "missing_target",
                    "indicator": "", "rows": 0, "data_rows": 0, "name_cols": "", "cols": 0,
                })
                continue
            rows = read_sheet_rows(z, target, shared)
            info = extract_sheet(sheet_name, rows)

            safe_name = sanitize_filename(sheet_name)
            # avoid collisions
            raw_path = raw_dir / f"{safe_name}.csv"
            norm_path = norm_dir / f"{safe_name}.csv"
            # handle duplicate sanitized names
            if raw_path.exists():
                i = 2
                while (raw_dir / f"{safe_name}_{i}.csv").exists():
                    i += 1
                raw_path = raw_dir / f"{safe_name}_{i}.csv"
                norm_path = norm_dir / f"{safe_name}_{i}.csv"

            write_raw_csv(raw_path, info)
            n_norm = write_normalized_csv(norm_path, info)

            # collect long rows
            for lr in iter_long_rows(info):
                long_rows.append(lr)
            # collect coefficients
            for cr in compute_coefficients_from_years(info):
                coeff_rows.append(cr)

            index_rows.append({
                "sheet": sheet_name,
                "target": target,
                "status": "ok",
                "indicator": info["indicator"],
                "rows": len(info["rows"]),
                "data_rows": len(info["data_rows"]),
                "name_cols": "|".join(info["name_cols"]),
                "cols": len(info["cols"]),
                "header_rows": "|".join(str(rows[i]["_row"]) for i in info["header_row_indices"] if i < len(rows)),
                "raw_csv": str(raw_path.relative_to(out_dir)),
                "normalized_csv": str(norm_path.relative_to(out_dir)),
            })
            print(f"  [{sheet_name}] rows={len(info['rows'])} data={len(info['data_rows'])} cols={len(info['cols'])} name_cols={info['name_cols']} -> {raw_path.name}")

    # write index
    index_path = out_dir / "sheets_index.csv"
    with index_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["sheet", "target", "status", "indicator", "rows", "data_rows", "name_cols", "cols", "header_rows", "raw_csv", "normalized_csv"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in index_rows:
            w.writerow(r)

    # write long values
    long_path = out_dir / "all_values_long.csv"
    with long_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["sheet", "indicator", "region_name", "block_name_col", "column", "header", "value_raw", "value_num", "is_year", "is_period"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in long_rows:
            w.writerow(r)

    # write coefficients
    coeff_path = out_dir / "coefficients_yoy_long.csv"
    with coeff_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["sheet", "indicator", "region_name", "period", "year_from", "year_to", "value_from", "value_to", "coefficient_yoy", "coeff_kind"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in coeff_rows:
            w.writerow(r)

    # also a wide coefficients matrix per sheet is not practical; the long format is the main one.
    # but also write a per-region coefficients summary? maybe too much. long is enough.

    print(f"\nDone.")
    print(f"  Index: {index_path}")
    print(f"  Raw CSVs: {raw_dir} ({len(index_rows)} sheets)")
    print(f"  Normalized CSVs: {norm_dir}")
    print(f"  Long values: {long_path} ({len(long_rows)} rows)")
    print(f"  YoY coefficients: {coeff_path} ({len(coeff_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
