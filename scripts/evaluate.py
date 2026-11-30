"""Measure FORGESCAN on an independent labelled set.

    python scripts/evaluate.py manifest.csv --out result.json [--exclude tuned_on.txt]

manifest.csv has the columns path,mode,label (mode: passport|image, label: genuine|fraud);
paths are relative to the manifest. --exclude lists SHA-256 hashes (one per line) of images
used for training or tuning: finding one in the manifest is an error. Nothing is stored and
duplicate search is not used. Errors count as "review", never as a success.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import analysis, evaluation, risk  # noqa: E402


def load_manifest(path: Path, excluded: set[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("The manifest is empty.")
    seen: dict[str, str] = {}
    for row in rows:
        if row.get("mode") not in ("passport", "image") or row.get("label") not in ("genuine", "fraud") or not row.get("path"):
            raise SystemExit(f"Bad manifest row: {row}")
        row["file"] = path.parent / row["path"]
        digest = hashlib.sha256(row["file"].read_bytes()).hexdigest()
        if digest in excluded:
            raise SystemExit(f"{row['path']} was used for training or tuning: remove it.")
        if digest in seen:
            raise SystemExit(f"{row['path']} is the same image as {seen[digest]}.")
        seen[digest] = row["path"]
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FORGESCAN on a labelled set")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()

    excluded = {line.strip().lower() for line in args.exclude.read_text().splitlines() if line.strip()} if args.exclude else set()
    rows = load_manifest(args.manifest, excluded)
    rules, results = risk.load_rules(), []
    for i, row in enumerate(rows, 1):
        entry = {"path": row["path"], "mode": row["mode"], "label": row["label"]}
        try:
            analyze = analysis.analyze_passport if row["mode"] == "passport" else analysis.analyze_image
            report = analyze(row["file"].name, row["file"].read_bytes())
            if report["model"]["simulated"]:
                raise SystemExit("Demo mode is on: simulated results cannot be evaluated.")
            r = risk.assess(report, rules)
            entry.update(score=r["score"], recommendation=r["recommendation"], reasons=[x["rule"] for x in r["reasons"]],
                         missing_evidence=r["missing_evidence"])
        except Exception as exc:
            entry.update(score=0.0, recommendation="review", error=f"{type(exc).__name__}: {exc}")
        results.append(entry)
        print(f"[{i}/{len(rows)}] {entry['path']}: {entry['label']} -> {entry['score']} {entry['recommendation']}", flush=True)

    summary = {mode: evaluation.summarize([r for r in results if r["mode"] == mode])
               for mode in ("passport", "image") if any(r["mode"] == mode for r in results)}
    if args.out:
        args.out.write_text(json.dumps({"rules": rules, "summary": summary, "results": results}, indent=1), encoding="utf-8")
    for mode, s in summary.items():
        print(f"\n{mode}: {s['fraud']} fraud, {s['genuine']} genuine")
        for key in ("fraud_not_approved", "fraud_rejected", "genuine_not_approved", "genuine_rejected"):
            v = s[key]
            print(f"  {key.replace('_', ' '):22} " + ("no samples" if v["rate"] is None else
                  f"{v['hits']}/{v['n']} = {v['rate']:.0%} (95% CI {v['low']:.0%} to {v['high']:.0%})"))
        for w in s["warnings"]:
            print("  WARNING:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
