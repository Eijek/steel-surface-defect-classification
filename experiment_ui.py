"""Dataset inspection and model selection for the local experiment interface."""
import io
import json
from pathlib import Path

import torch
from flask import Blueprint, jsonify, request, send_file, abort
from PIL import Image, ImageOps
from torchvision import models
import visualize
from train import CLASSES

ROOT = Path(__file__).resolve().parent
experiment = Blueprint("experiment", __name__)
active = {"id": "release", "name": "正式增强模型"}


def catalog():
    release = ROOT / "resnet18-strict-augmented.pt"
    if not release.is_file():
        release = ROOT.parent / "resnet18-strict-augmented.pt"
    files = {"release": release}
    files.update({folder.name: folder / "best.pt" for folder in (ROOT / "live-runs").glob("*")
                  if folder.is_dir() and (folder / "best.pt").is_file()})
    return {key: path for key, path in files.items() if path.is_file()}


@experiment.get("/api/models")
def model_list():
    rows = []
    for key, path in catalog().items():
        metric = ROOT / "formal-test-metrics.json" if key=="release" else path.parent / "test_metrics.json"
        if key=="release" and not metric.is_file():
            metric = ROOT.parent / "cv5-audit" / "strict-augmented" / "test_metrics.json"
        rows.append(dict(id=key, name="正式增强模型" if key=="release" else "现场实验 "+key,
                         size_mb=round(path.stat().st_size/1024**2,1),
                         metrics=json.loads(metric.read_text(encoding="utf-8")) if metric.is_file() else None))
    return jsonify(models=rows, active=active)


@experiment.post("/api/models/select")
def model_select():
    options = request.get_json(silent=True) or {}
    key = options.get("id")
    if not isinstance(key,str) or key not in catalog():
        return jsonify(error="模型不存在。"),404
    try:
        visualize.select_model(catalog()[key])
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return jsonify(error=f"模型加载失败：{error}"),400
    active.update(id=key,name="正式增强模型" if key=="release" else "现场实验 "+key)
    return jsonify(active)


@experiment.get("/api/models/<key>/download")
def download(key):
    path=catalog().get(key)
    if path is None: abort(404)
    return send_file(path,as_attachment=True,download_name="resnet18-"+key+".pt")


@experiment.get("/api/environment")
def environment():
    model=models.resnet18(weights=None)
    model.fc=torch.nn.Linear(model.fc.in_features,6)
    return jsonify(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                   cuda=torch.version.cuda, torch=str(torch.__version__),
                   parameters=sum(p.numel() for p in model.parameters()),structure=str(model))


@experiment.get("/api/samples/<code>")
def sample(code):
    if code not in CLASSES: abort(404)
    rows=json.loads((ROOT/"strict_split.json").read_text(encoding="utf8"))
    row=next(r for r in rows if r["label"]==CLASSES.index(code) and r["split"]=="train")
    with Image.open(ROOT/row["path"]) as source:
        image=source.convert("RGB")
    if request.args.get("augmented")=="1":
        image=ImageOps.mirror(image).rotate(15)
    buffer=io.BytesIO()
    image.save(buffer,format="PNG");buffer.seek(0)
    return send_file(buffer,mimetype="image/png")
