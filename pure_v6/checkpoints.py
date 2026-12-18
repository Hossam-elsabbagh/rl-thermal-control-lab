"""Preserve the endpoint resume bundles for the selected training cohorts."""
import hashlib
import json
import shutil

from pure_v6.campaign import config
from pure_v6.data import MODELS,RESULTS,RESUME,ROOT,write


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def archive():
    files=[]
    settings=config()
    for task in ("goal","tariff"):
        selected=json.loads((RESULTS/"selection"/f"{task}.json").read_text())["winner"]
        cohorts={"confirm":settings["confirmation_seeds"]}
        if task=="tariff":
            cohorts["extended"]=settings["search_seeds"]
        for stage,seeds in cohorts.items():
            for seed in seeds:
                filename=f"{seed}.pt"
                original=RESUME/stage/selected/filename
                output=MODELS/"checkpoints"/stage/selected/filename
                expected=checksum(original)
                if not output.exists():
                    output.parent.mkdir(parents=True,exist_ok=True)
                    with original.open("rb") as source,output.open("xb") as stream:
                        shutil.copyfileobj(source,stream)
                if checksum(output)!=expected:
                    raise ValueError(f"Endpoint checkpoint checksum mismatch: {output.name}")
                files.append(dict(path=output.relative_to(ROOT).as_posix(),stage=stage,recipe=selected,
                                  seed=seed,sha256=expected,bytes=output.stat().st_size))
    write(RESULTS/"optimizer_checkpoint_manifest.json",
          dict(artifacts=files,retrieval="git lfs pull --include='models/v6/checkpoints/**'"))
    print("Archived",len(files),"optimizer endpoints,",sum(f["bytes"] for f in files),"bytes")


if __name__=="__main__":
    archive()
