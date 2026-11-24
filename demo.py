"""Local image upload demo. Run: python demo.py."""
from pathlib import Path

from flask import Flask, render_template_string, request
from PIL import Image, UnidentifiedImageError
import torch

from predict import WEIGHT_FILE, checkpoint_exists, predict

ROOT = Path(__file__).resolve().parent
NAMES = dict(Cr='龟裂', In='夹杂', Pa='斑块', PS='麻点', RS='轧入氧化皮', Sc='划痕')
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>钢材表面缺陷初筛</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef2f3;color:#172e37;font:16px/1.65 'Microsoft YaHei',sans-serif}
main{max-width:680px;margin:7vh auto;padding:36px;background:white;border-top:6px solid #00746c;border-radius:10px}
h1{margin:0;font-size:30px}p{color:#475f67}label,input,button{display:block;margin:12px 0}
button{background:#006a62;color:white;border:0;border-radius:6px;padding:11px 20px;font:inherit;cursor:pointer}
li{padding:5px 0}meter{width:45%;margin:0 12px}.error{color:#a12621}
@media(max-width:720px){main{margin:20px;padding:22px}}
</style><main>
<h1>钢材表面缺陷初筛</h1>
<p>上传一张热轧钢材表面照片，查看六种缺陷的模型评分。</p>
<form method="post" enctype="multipart/form-data">
<label for="image">选择图片（PNG、JPEG、BMP，最大 8 MB）</label>
<input type="file" id="image" name="image" accept=".png,.jpeg,.jpg,.bmp" required>
<button>识别缺陷</button></form>
{% if error %}<p class="error" role="alert">{{error}}</p>{% endif %}
{% if scores %}<h2>预测类别 · {{scores[0][0]}}</h2><ol aria-label="各类别模型评分">
{% for name,score in scores %}<li>{{name}} <meter min="0" max="1" value="{{score}}"></meter> {{'%.1f'|format(score*100)}}%</li>{% endfor %}
</ol>{% endif %}
<p>模型只涵盖六类已知缺陷。请结合人工复核完成质检。</p>
</main></html>"""

@app.errorhandler(413)
def too_large(_):
    return render_template_string(PAGE, error='文件超过 8 MB。', scores=None), 413

@app.route('/', methods=['GET', 'POST'])
def index():
    scores, error, status = None, None, 200
    if request.method == 'POST':
        uploaded = request.files.get('image')
        weights = WEIGHT_FILE
        if not uploaded or not uploaded.filename:
            error, status = '请选择图片。', 400
        elif not checkpoint_exists(weights):
            error, status = '未找到训练权重。', 503
        else:
            try:
                scores = [(NAMES[key], score) for key, score in predict(uploaded.stream, weights).items()]
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
                error, status = '无法读取图片，请更换文件。', 400
    return render_template_string(PAGE, scores=scores, error=error), status

if __name__ == '__main__':
    torch.set_num_threads(4)
    app.run(host='127.0.0.1', port=7860)
