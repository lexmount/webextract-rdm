"""Read-only field-cardinality audit of the public LiveWeb-IE data, without model calls.

Pass --root /path/to/LiveWeb_IE (the directory containing dataset.json).
Only aggregate statistics and digests are exported. Raw examples stay local.
"""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import html
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit

SOURCE = "34b56496f221e41ae44d137b7c42e38e57702c70"
DATASET_HASH = "122dbef831a6903344b2922529e37267272198a9ad938e49414e1f95693d8fbf"
URL_FIELD = re.compile(r"link|url|uri|href|image|img|photo|poster|thumb|logo|badge|banner|fanart|avatar|icon|pdf|video|youtube", re.I)


def normalize(raw: str, field: str, url: str) -> str:
    text = html.unescape(raw).replace("\xa0", " ").strip()
    if not text:
        return ""
    if URL_FIELD.search(field):
        try:
            up = urlsplit(urljoin(url, text))
            if up.scheme and up.netloc:
                return up.netloc.lower().removeprefix("www.") + up.path.rstrip("/") + ("?" + up.query if up.query else "")
        except ValueError:
            pass
        return text.rstrip("/").lower()
    return " ".join(text.lower().split())


def references(lines, stats):
    by_url = {}
    for row in lines[2:]:
        if not row.strip():
            continue
        item = re.match(r'^\s*(?:"([^"]+)"|(\S+))\s+(\d+)(?:\s+(.*))?$', row)
        if not item:
            stats["nonmatching_lines_skipped"] += 1
            continue
        quoted, unquoted, count, raw = item.groups()
        if (quoted or unquoted).strip() in by_url:
            stats["repeated_annotation_urls"] += 1
        by_url[(quoted or unquoted).strip()] = [
            v.strip() for v in (raw or "").split("\t")
            if int(count) and v.strip() and v.strip() != "<NULL>"
        ]
    return by_url


def audit(root: Path):
    files = {}
    def read(rel):
        f = (root / rel).resolve()
        if not f.is_relative_to(root.resolve()):
            raise ValueError("Input path outside dataset")
        raw = f.read_bytes()
        files[f.relative_to(root.resolve()).as_posix()] = sha256(raw).hexdigest()
        return raw.decode("utf-8", errors="replace")
    data = json.loads(read("dataset.json"))
    if files["dataset.json"] != DATASET_HASH:
        raise ValueError("Unexpected catalog. Use the pinned upstream release.")
    field_map = {}
    stats = Counter()
    ids, groups, affected = set(), {}, set()
    query_types = Counter()
    for site, questions in data.items():
        for line in read(f"{site}/group/group.jsonl").splitlines():
            if line.strip():
                for gid, group in json.loads(line).items():
                    groups[site, gid] = group["group_url"]
                    stats["repeated_urls_in_groups"] += len(group["group_url"]) - len(set(group["group_url"]))
        for q in questions:
            qid = q["sample_id"]
            if qid in ids:
                raise ValueError("Duplicate query")
            ids.add(qid)
            query_types[q["type"]] += 1
            for name, path in q["label"].items():
                key = (site, q["group_id"], name)
                field = field_map.setdefault(key, {"file": path, "array": False, "ids": []})
                if field["file"] != path:
                    raise ValueError("Inconsistent attribute labels")
                # Reproduce the measured adapter. No label value determines this decision.
                field["array"] |= q["type"] in {"type_2", "type_4"}
                field["ids"].append(qid)
    matrix = {"array": Counter(), "scalar": Counter()}
    collisions, source_groups = 0, set()
    for (site, gid, name), field in field_map.items():
        gt = references(read(field["file"]).splitlines(), stats)
        urls = set(groups[site, gid] or list(gt))
        if not gt:
            raise ValueError("Missing annotations")
        n = sum(len({normalize(v, name, u) for v in gt.get(u, [])} - {""}) > 1 for u in urls)
        kind = "array" if field["array"] else "scalar"
        matrix[kind]["multiple" if n else "at_most_one"] += 1
        if n and kind == "scalar":
            affected.update(field["ids"])
            collisions += n
            source_groups.add((site, gid))
    return dict(parser_notes=stats, release=SOURCE, catalog_sha256=DATASET_HASH, input_files=len(files),
                inputs_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                sites=len(data), groups=len({(s, g) for s, g, _ in field_map}),
                queries=len(ids), queries_per_type=dict(sorted(query_types.items())),
                group_fields=len(field_map), group_field_counts=matrix,
                scalar_with_multiple_reference_values=dict(
                    queries=len(affected), groups=len(source_groups), group_url_field_instances=collisions),
                model_calls=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(json.dumps(audit(cli.parse_args().root), ensure_ascii=False, indent=2, sort_keys=True))
