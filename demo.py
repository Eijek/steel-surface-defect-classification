# -*- coding: utf-8 -*-
"""钢材表面缺陷初筛 Demo（Grad-CAM 可视化版）。运行: python demo.py"""
import sys
import webbrowser

from flask import Flask, render_template_string, request
from PIL import Image, UnidentifiedImageError
import torch

from visualize import analyze
from live_training import training
from experiment_ui import experiment, active

app = Flask(__name__)
app.register_blueprint(training)
app.register_blueprint(experiment)
app.context_processor(lambda: {"selected_model": active["name"]})
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
LOCAL_HOST = '::1'
LOCAL_PORT = 7861

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>钢材表面缺陷初筛</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#eef2f3;color:#172e37;font:15px/1.55 'Microsoft YaHei',sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:22px 26px 30px}
header{border-top:6px solid #00746c;background:#fff;border-radius:10px;padding:18px 24px;margin-bottom:14px}
h1{margin:0;font-size:26px;letter-spacing:.5px}
.sub{margin:4px 0 0;color:#5b7078;font-size:13px}
.training-link{display:inline-block;margin-top:10px;color:#006a62;font-weight:700}
.app-nav{position:fixed;inset:0 auto 0 0;width:190px;background:#10242c;color:#fff;padding:26px 18px;display:flex;flex-direction:column;gap:20px}
.app-nav a{color:#d6e7e9;text-decoration:none}
.app-nav small{margin-top:auto;font-size:12px;line-height:1.8;color:#a4bec5}
body{padding-left:190px}
.sample-gallery{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:20px 0}
.sample-gallery img{width:100%;aspect-ratio:1;object-fit:contain}
.sample-gallery figure{margin:0;min-width:0}
section[id],header[id]{scroll-margin-top:16px}
pre{white-space:pre-wrap;background:#10242c;color:#d6e7e9;padding:18px;max-height:380px;overflow:auto}
.model-table{overflow:auto}
.model-table table{width:100%;border-collapse:collapse}
.model-table th,.model-table td{text-align:left;padding:12px 6px;border-bottom:1px solid #dce5e7}
.model-table a{color:#006a62}
@media(max-width:900px){body{padding-left:0}.app-nav{position:static;width:auto;flex-direction:row;flex-wrap:wrap;gap:14px}.app-nav small{width:100%}.sample-gallery{grid-template-columns:repeat(3,1fr)}}
.card{background:#fff;border-radius:10px;padding:18px 22px;margin-bottom:14px}
.upload{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
input[type=file]{font:inherit;font-size:14px}
button{background:#006a62;color:#fff;border:0;border-radius:6px;padding:10px 22px;font:inherit;cursor:pointer;white-space:nowrap}
button:hover{background:#00746c}
.error{color:#a12621;margin:10px 0 0;font-size:14px}
.result-head{display:flex;align-items:baseline;gap:14px;border-bottom:1px solid #e3e9ea;padding-bottom:12px;margin-bottom:16px;flex-wrap:wrap}
.pred{font-size:30px;font-weight:700;color:#006a62}
.conf{font-size:17px;color:#a1401c;font-weight:600}
.tag{margin-left:auto;background:#eef5f4;color:#006a62;border:1px solid #cfe2df;border-radius:20px;padding:4px 12px;font-size:12px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
figure{margin:0}
figure img{width:100%;display:block;border:1px solid #dfe7e8;border-radius:7px;background:#f6f8f8}
figcaption{font-size:13px;color:#4a6169;margin-top:6px;text-align:center}
.scores{margin-top:16px;border-top:1px solid #e3e9ea;padding-top:14px}
.scores h2{font-size:15px;margin:0 0 10px;color:#31474e}
.row{display:flex;align-items:center;gap:10px;margin:6px 0}
.row .nm{width:82px;font-size:14px;flex:none}
.bar{flex:1;height:15px;background:#eef2f2;border-radius:8px;overflow:hidden}
.bar i{display:block;height:100%;background:#9db9b6;border-radius:8px}
.row.top .bar i{background:#006a62}
.row.top .nm{font-weight:700;color:#006a62}
.val{width:60px;text-align:right;font-size:13px;font-variant-numeric:tabular-nums;flex:none}
.note{margin:14px 0 0;padding:10px 14px;background:#fbf7ea;border-left:3px solid #d8a83a;color:#6b5a2c;font-size:12.5px;line-height:1.6}
footer{color:#7b8f95;font-size:12px;text-align:center;padding:4px 0 0}
@media(max-width:760px){.grid3{grid-template-columns:1fr 1fr}.wrap{padding:14px}}
</style>
<div class="wrap">
{% include 'experiment_ui.html' %}
<header id="recognition">
  <h1>钢材表面缺陷初筛</h1>
  <p class="sub">上传一张热轧钢材表面照片 · 输出缺陷类别、六类评分与模型关注区域可视化</p>
  <a class="training-link" href="#live-training">现场 GPU 训练 ↓</a>
  <p class="active-model">当前模型 {{ selected_model }}</p>
</header>

<div class="card">
  <form class="upload" method="post" enctype="multipart/form-data">
    <input type="file" id="image" name="image" accept=".png,.jpeg,.jpg,.bmp" required>
    <button>识别缺陷</button>
    <span style="color:#7b8f95;font-size:12.5px">支持 PNG / JPEG / BMP，最大 8 MB · 可试 examples 目录里的样例图</span>
  </form>
  {% if error %}<p class="error">{{error}}</p>{% endif %}
</div>

{% if scores %}
<div class="card">
  <div class="result-head">
    <span class="pred">{{scores[0][0]}}</span>
    <span class="conf">{{'%.2f'|format(scores[0][1]*100)}}%</span>
    <span class="tag">ResNet18 · 六分类整图识别 · 疑似区域 {{n_boxes}} 处</span>
  </div>

  <div class="grid3">
    <figure><img src="{{orig}}" alt="原图"><figcaption>上传原图</figcaption></figure>
    <figure><img src="{{marked}}" alt="疑似区域"><figcaption>疑似缺陷区域（自动框选）</figcaption></figure>
    <figure><img src="{{heat}}" alt="热力图"><figcaption>Grad-CAM 类激活热力图</figcaption></figure>
  </div>

  <div class="scores">
    <h2>六类模型评分</h2>
    {% for name,score,top in scores %}
    <div class="row {% if top %}top{% endif %}">
      <span class="nm">{{name}}</span>
      <span class="bar"><i style="width:{{'%.2f'|format(score*100)}}%"></i></span>
      <span class="val">{{'%.2f'|format(score*100)}}%</span>
    </div>
    {% endfor %}
  </div>

  <p class="note">说明：本系统为<strong>整图分类</strong>模型，不具备目标检测能力。热力图与方框来自 Grad-CAM 类激活响应，表示模型判定时所关注的区域，属于<strong>可解释性可视化</strong>，并非像素级缺陷标注。实际质检请结合人工复核。</p>
</div>
{% endif %}

{% include 'live_training.html' %}
{% include 'model_manager.html' %}
<footer>NEU-CLS · ResNet18 · 模型仅涵盖六类已知缺陷</footer>
</div></html>"""

@app.errorhandler(413)
def too_large(_):
    return render_template_string(PAGE, error='文件超过 8 MB。',
                                  scores=None, orig=None, marked=None, heat=None, n_boxes=0), 413

@app.route('/', methods=['GET', 'POST'])
def index():
    ctx = dict(scores=None, error=None, orig=None, marked=None, heat=None, n_boxes=0)
    status = 200
    if request.method == 'POST':
        uploaded = request.files.get('image')
        if not uploaded or not uploaded.filename:
            ctx['error'], status = '请选择图片。', 400
        else:
            try:
                scores, o, m, h, n = analyze(uploaded.stream)
                ctx = dict(scores=scores, error=None, orig=o, marked=m, heat=h, n_boxes=n)
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                ctx['error'], status = '无法读取图片，请更换文件。', 400
    return render_template_string(PAGE, **ctx), status

if __name__ == '__main__':
    torch.set_num_threads(4)
    if '--open-browser' in sys.argv:
        from werkzeug.serving import make_server

        with make_server(LOCAL_HOST, LOCAL_PORT, app, threaded=True) as server:
            url = f'http://[{LOCAL_HOST}]:{LOCAL_PORT}/'
            print(f'服务已启动：{url}。请保持此窗口打开。', flush=True)
            webbrowser.open(url)
            server.serve_forever()
    else:
        app.run(host=LOCAL_HOST, port=LOCAL_PORT)
