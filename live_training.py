"""Local GPU training and a stream of metrics emitted by the actual trainer."""
import json
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from flask import Blueprint, Response, jsonify, redirect, request
from train import BATCH_SIZE, CLASSES
from visualize import NAMES

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "strict_split.json"
LIVE_RUNS = ROOT / "live-runs"
training = Blueprint("training", __name__, template_folder="templates")
changed = threading.Condition()


def epoch_point(entry):
    return dict(epoch=entry["epoch"], loss=entry["train_loss"], f1=entry["validation"]["macro_f1"],
                test_f1=entry["test_preview"]["macro_f1"], test_accuracy=entry["test_preview"]["accuracy"],
                train_images=entry["train_images"], batches=entry["batches"],
                last_batch_images=entry["last_batch_images"], validation_loss=entry["validation"].get("loss"),
                train_accuracy=entry.get("train_accuracy"), validation_accuracy=entry["validation"]["accuracy"])


def test_summary(test):
    return {key: test[key] for key in ("accuracy", "macro_f1", "selected_epoch")}


def restore_completed_run():
    if LIVE_RUNS.is_dir():
        for metrics_file in sorted(LIVE_RUNS.glob("*/history.json"),
                                   key=lambda file: file.stat().st_mtime, reverse=True):
            folder = metrics_file.parent
            try:
                config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                points = [epoch_point(item) for item in
                          json.loads((folder / "history.json").read_text(encoding="utf-8"))]
                target = config["epochs"]
                if not points:
                    continue
                completed = len(points) == target and (folder / "test_metrics.json").is_file()
                if not completed and not (folder / "checkpoint.pt").is_file():
                    continue
                test = test_summary(json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))) if completed else None
                last = points[-1]
                return dict(id=folder.name, status="done" if completed else "stopped", revision=0, points=points, test=test,
                            device=config["gpu"], target=target, augment=config["augment"],
                            settings={key: config.get(key, default) for key, default in
                                      (("batch_size", 32), ("lr", 1e-4), ("weight_decay", 1e-4), ("optimizer", "AdamW"))},
                            batch=dict(epoch=last["epoch"], batch=last["batches"], batches=last["batches"],
                                       batch_images=last["last_batch_images"], seen_images=last["train_images"],
                                       total_images=last["train_images"]))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return {"id": None, "status": "idle", "revision": 0}


run = restore_completed_run()


@training.app_context_processor
def training_template_context():
    def split_summary():
        if not MANIFEST.is_file():
            return None
        splits = ("train", "val", "test")
        count = [{split: 0 for split in splits} for _ in CLASSES]
        for row in json.loads(MANIFEST.read_text(encoding="utf-8")):
            count[row["label"]][row["split"]] += 1
        totals = {split: sum(entry[split] for entry in count) for split in splits}
        full_batches, tail = divmod(totals["train"], BATCH_SIZE)
        return dict(classes=[dict(code=code, name=NAMES[code], **entry)
                             for code, entry in zip(CLASSES, count, strict=True)],
                    totals=totals, batches=full_batches + bool(tail), batch_size=BATCH_SIZE, tail=tail)

    return {"training_split_summary": split_summary}


def update(**fields):
    with changed:
        run.update(fields)
        run["revision"] += 1
        changed.notify_all()


def train(command, log_file):
    epochs = []
    test = None
    stopped = False
    try:
        with log_file.open("w", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            for raw_line in process.stdout:
                log.write(raw_line)
                log.flush()
                line = raw_line.strip()
                if line.startswith("Device:"):
                    update(device=line.removeprefix("Device: ").split(";")[0], status="running")
                elif line.startswith("BATCH "):
                    update(batch=json.loads(line[6:]))
                elif line.startswith("{"):
                    entry = json.loads(line)
                    if {"epoch", "train_loss", "validation"} <= entry.keys():
                        epochs.append(epoch_point(entry))
                        update(points=list(epochs))
                elif line == "STOPPED":
                    stopped = True
                elif line.startswith("TEST "):
                    test = json.loads(line[5:])
            code = process.wait()
        if stopped and code == 0:
            update(status="stopped", message="已在轮次边界保存，可继续训练。")
        elif code or test is None:
            update(status="error", message="训练进程未能完成，请查看本次运行日志。")
        else:
            update(status="done", test=test_summary(test))
    except (OSError, ValueError, KeyError) as error:
        update(status="error", message=f"训练中断：{error}")


@training.get("/training")
def page():
    return redirect("/#live-training")


@training.post("/api/training")
def start():
    options = request.get_json(silent=True)
    if not isinstance(options, dict) or type(options.get("epochs")) is not int or not 1 <= options["epochs"] <= 100 or type(options.get("augment")) is not bool:
        return jsonify(error="请选择训练组别和轮数。"), 400
    batch_size = options.get('batch_size', 32)
    optimizer = options.get('optimizer', 'AdamW')
    lr = options.get('lr', 1e-4)
    decay = options.get('weight_decay', 1e-4)
    if (type(batch_size) is not int or batch_size not in (8,16,32,64) or optimizer not in ('AdamW','Adam','SGD')
            or type(lr) not in (float,int) or not 0 < lr <= .1
            or type(decay) not in (float,int) or not 0 <= decay <= 1):
        return jsonify(error='训练参数无效。'), 400
    with changed:
        if run["status"] in ("starting", "running", "stopping"):
            return jsonify(error="已有训练正在运行。"), 409
        import torch
        if not torch.cuda.is_available():
            return jsonify(error="当前 Python 的 PyTorch 无法使用 CUDA，请用 GPU 启动脚本。"), 503
        if not MANIFEST.is_file() or not (ROOT / "data" / "NEU-CLS").is_dir():
            return jsonify(error="缺少 NEU-CLS 数据或严格划分文件。"), 503
        run_id = uuid.uuid4().hex[:12]
        destination = LIVE_RUNS / run_id
        destination.mkdir(parents=True)
        command = [
            sys.executable, "-X", "utf8", "-u", str(ROOT / "train.py"), "--require-cuda",
            "--split-manifest", str(MANIFEST), "--output-dir", str(destination), "--live-monitor",
            "--epochs", str(options["epochs"]),
        ]
        command.extend(['--batch-size',str(batch_size),'--lr',str(lr),'--weight-decay',str(decay),'--optimizer',optimizer])
        if options["augment"]:
            command.append("--augment")
        run.clear()
        run.update(id=run_id, status="starting", revision=0, points=[], device=torch.cuda.get_device_name(0),
                   target=options["epochs"], augment=options["augment"],
                   settings=dict(batch_size=batch_size, lr=lr, weight_decay=decay, optimizer=optimizer))
        threading.Thread(target=train, args=(command, destination / "training.log"), daemon=True).start()
        return jsonify(run), 202


@training.get("/api/training")
def status():
    with changed:
        return jsonify(run)


@training.get("/api/training/<run_id>/events")
def stream(run_id):
    def events():
        revision = -1
        while True:
            with changed:
                fresh = changed.wait_for(lambda: run["id"] != run_id or run["revision"] != revision, timeout=10)
                state = dict(run)
            if state["id"] != run_id:
                yield 'data: {"status":"replaced"}\n\n'
                return
            if not fresh:
                yield ": keepalive\n\n"
                continue
            revision = state["revision"]
            yield f"data: {json.dumps(state)}\n\n"
            if state["status"] in ("done", "error", "stopped"):
                return

    return Response(events(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@training.post('/api/training/stop')
def stop():
    with changed:
        if run['status'] not in ('starting','running','stopping'):
            return jsonify(error='当前没有训练任务。'),409
        (LIVE_RUNS/run['id']/'stop.request').touch()
        update(status='stopping', message='本轮结束后保存并停止。')
        return jsonify(run)


@training.post('/api/training/resume')
def resume():
    with changed:
        if run['status'] != 'stopped':
            return jsonify(error='请先停止训练。'),409
        folder = LIVE_RUNS/run['id']
        if not (folder/'checkpoint.pt').is_file():
            return jsonify(error='尚无完整轮次的检查点。'),409
        config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        command=[sys.executable,'-X','utf8','-u',str(ROOT/'train.py'),'--require-cuda','--live-monitor',
                 '--resume','--split-manifest',str(MANIFEST),'--output-dir',str(folder),
                 '--epochs',str(config['epochs']),'--batch-size',str(config['batch_size']),
                 '--lr',str(config['lr']),'--weight-decay',str(config['weight_decay']),'--optimizer',config['optimizer']]
        if config['augment']: command.append('--augment')
        (folder/'stop.request').unlink(missing_ok=True)
        update(status='starting',message='',points=[],test=None)
        threading.Thread(target=train,args=(command,folder/'resume.log'),daemon=True).start()
        return jsonify(run)
