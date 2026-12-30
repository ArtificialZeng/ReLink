"""Optional: verify the LeRobot published score log without downloading model weights."""

from urllib.request import urlopen
from hashlib import sha256
import json

url = "https://huggingface.co/lerobot/diffusion_pusht/resolve/046fc281b07dcb97b191aaf3d48b457347f3dabe/eval_info.json"
with urlopen(url, timeout=60) as f:
    raw = f.read()
assert (
    sha256(raw).hexdigest()
    == "94ec32a9c500e284dc7cdf13fc9b5a3f1a86fd25f898098f799ef254ee917613"
)
rows = json.loads(raw)["per_episode"]
assert [r["seed"] for r in rows] == list(range(1000, 1500))
assert sum(x["success"] for x in rows) == 327
print("LeRobot public evaluation log: 327/500. Historical comparison only.")
