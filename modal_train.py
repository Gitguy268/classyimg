import json
import os
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("classyimg")
volume = modal.Volume.from_name("classyimg-runs", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install_from_requirements(str(ROOT / "requirements.txt"))
         .env({"HF_HOME": "/storage/hf"})
         .add_local_python_source("classyimg"))


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/storage": volume})
def fit(train_per_class: int, test_per_class: int):
    from classyimg.train import save, train

    result = train(train_per_class, test_per_class, device="cuda")
    run_id = uuid4().hex
    result.update(platform="Modal", run_id=run_id)
    save(result, Path("/storage/runs") / run_id / "classyimg.json")
    volume.commit()
    return result


@app.local_entrypoint()
def main(train_per_class: int = 32, test_per_class: int = 32):
    result = fit.remote(train_per_class, test_per_class)
    target = ROOT / "weights" / "classyimg.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix("." + result["run_id"] + ".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    os.replace(pending, target)
    print(f"Saved {target} from Modal run {result['run_id']}")
    print(json.dumps(result["metrics"], indent=2))
