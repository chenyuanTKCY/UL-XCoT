import json
import os
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "config.json"
with _path.open(encoding="utf-8") as stream:
    settings = json.load(stream)

if os.getenv("ULXCOT_CONFIG"):
    with open(os.environ["ULXCOT_CONFIG"], encoding="utf-8") as stream:
        settings.update(json.load(stream))


for name, variable in (("query_diff", "QUERY_DIFF"), ("judge_model", "MODEL_NAME")):
    if os.getenv(variable):
        settings[name] = os.environ[variable]
if os.getenv("DEVICE") or os.getenv("DEVICE_ID"):
    settings["device"] = int(os.getenv("DEVICE") or os.environ["DEVICE_ID"].split(",")[0])


def add_svd_argument(parser):
    parser.add_argument(
        "--svd_stages", type=int, choices=(1, 2),
        help="Use direct SVD (1) or two-stage SVD with fine-grained subspace refinement (2).",
    )


def resolve_svd_stages(value=None):
    if value is None:
        value = settings["svd_stages"]
    if value is None:
        return 2
    if type(value) is not int or value not in (1, 2):
        raise ValueError("svd_stages must be 1 or 2")
    return value


def require(*names):
    missing = [name for name in names if settings[name] in (None, "", {})]
    if missing:
        raise ValueError("Missing configuration: " + ", ".join(missing))
    if len(names) == 1:
        return settings[names[0]]
