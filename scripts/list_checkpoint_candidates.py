"""List archived checkpoints to review before any deletion."""
import json

from environment.scenarios import ROOT
from scripts.evaluation import write_csv


def main():
    documents = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "docs").glob("*.md"))
    protected = set()
    for manifest in (ROOT / "results").glob("*/*/frozen.json"):
        data = json.loads(manifest.read_text())
        protected.update(row["checkpoint"].replace(chr(92), "/") for row in data["models"])
    rows = []
    for mode in ("full", "quick"):
        for progress in (ROOT / "models" / mode).glob("*/*/progress.json"):
            history = json.loads(progress.read_text())
            for path in sorted(progress.parent.glob("steps_*")):
                relative = path.relative_to(ROOT).as_posix()
                if (path.name in (history["best"], history["latest"]) or relative in protected
                        or path.name in documents):
                    continue
                rows.append({"path": relative, "bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
                             "status": "candidate; review and approval required"})
    write_csv(ROOT / "results/v2/checkpoint_cleanup_candidates.csv", rows)
    print(f"{len(rows)} review candidates. No files were deleted.")


if __name__ == "__main__":
    main()
