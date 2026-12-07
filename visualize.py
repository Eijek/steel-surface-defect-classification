# -*- coding: utf-8 -*-
"""Grad-CAM 可视化：预测六类评分 + 模型关注区域热力图 + 疑似缺陷框。

说明：本项目是整图分类模型（ResNet18），没有检测头。
热力图与方框来自 Grad-CAM 的类激活响应，表示"模型判断时所关注的区域"，
不是像素级缺陷标注，不能当作目标检测结果使用。
"""
import base64
import io
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from torchvision import models

from train import transform, CLASSES, load_checkpoint

NAMES = dict(Cr='龟裂', In='夹杂', Pa='斑块', PS='麻点', RS='轧入氧化皮', Sc='划痕')
DISPLAY = 320
THRESH = 0.62
MAX_SPAN = 0.62      # 单个框最大边长（相对整图），防止框盖住全图
ALPHA = 0.58

_FONT = None
def _font(size):
    global _FONT
    if _FONT is None:
        for p in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf',
                  r'C:\Windows\Fonts\msyhbd.ttc']:
            if Path(p).is_file():
                try:
                    _FONT = ImageFont.truetype(p, size); return _FONT
                except Exception:
                    pass
        _FONT = ImageFont.load_default()
    return _FONT

# ---------- 模型缓存 ----------
_MODEL = None
_MODEL_LOCK = threading.RLock()
_ACTIVE_PATH = None

def _locate_weights():
    """自适应定位权重：优先正式采用的严格复跑有增强权重，其次本地 runs。"""
    here = Path(__file__).resolve().parent
    # 1) 完整权重文件（github-upload 发布包 / outputs 根目录）
    for p in [here / 'resnet18-strict-augmented.pt',
              here.parent.parent / 'outputs' / 'resnet18-strict-augmented.pt',
              here.parent / 'resnet18-strict-augmented.pt']:
        if p.is_file():
            return p
    # 2) 分片权重（GitHub 仓库为绕过体积限制拆成两份）
    parts = [here / 'resnet18-weights-part1.bin', here / 'resnet18-weights-part2.bin']
    if all(p.is_file() for p in parts):
        return io.BytesIO(b''.join(p.read_bytes() for p in parts))
    # 3) 本地训练产物
    for p in [here / 'runs' / 'augmented' / 'best.pt',
              here / 'runs' / 'baseline' / 'best.pt']:
        if p.is_file():
            return p
    raise FileNotFoundError('未找到模型权重，请确认 resnet18-strict-augmented.pt 或 runs/*/best.pt 存在')

def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    ckpt = load_checkpoint(_ACTIVE_PATH or _locate_weights())
    m = models.resnet18(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, len(CLASSES))
    m.load_state_dict(ckpt['state_dict'])
    m.eval()
    _MODEL = m
    return m

# ---------- 配色 ----------
def _colormap(t):
    """蓝→青→绿→黄→红，返回 uint8 RGB 数组。"""
    stops = np.array([
        [0.00,  12,  32, 120],
        [0.22,   0, 140, 220],
        [0.45,   0, 205, 160],
        [0.68, 245, 210,  40],
        [0.85, 240, 120,  20],
        [1.00, 200,  25,  30],
    ])
    x = np.clip(t, 0, 1)
    out = np.zeros((*x.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        a, b = stops[i], stops[i + 1]
        m = (x >= a[0]) & (x <= b[0])
        w = (x[m] - a[0]) / (b[0] - a[0] + 1e-8)
        for c in range(3):
            out[..., c][m] = a[1 + c] + (b[1 + c] - a[1 + c]) * w
    return out.astype(np.uint8)

def _to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()

# ---------- Grad-CAM ----------
def _cam(model, x, target):
    feats, grads = {}, {}
    def fwd_hook(m, i, o):
        feats['v'] = o                 # 不返回任何值
    def bwd_hook(m, gi, go):
        grads['v'] = go[0]             # 不返回任何值，否则会被当作改写梯度
    h1 = model.layer4.register_forward_hook(fwd_hook)
    h2 = model.layer4.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        out = model(x)
        out[0, target].backward()
    finally:
        h1.remove(); h2.remove()
    f, g = feats['v'][0], grads['v'][0]
    w = g.mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * f).sum(0)).detach()
    cam = F.interpolate(cam[None, None], size=(128, 128), mode='bilinear',
                        align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.numpy()

def _boxes(cam):
    """从高响应区提取候选框，返回相对 0..1 坐标，最多 3 个。

    特征图仅 4x4，插值后响应会弥散成大片，因此采用自适应阈值：
    取「全局固定阈值」与「峰值的一定比例」中较高者，只保留核心响应。
    对过大的连通块，围绕响应质心收缩到 MAX_SPAN 以内。
    """
    peak = float(cam.max())
    thr = max(THRESH, peak * 0.72)
    mask = cam > thr
    lab, n = ndimage.label(mask)
    found = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < 8:
            continue
        local_peak = float(cam[lab == i].max())
        found.append((len(xs) * local_peak, xs.min(), ys.min(), xs.max(), ys.max()))
    if not found:
        y, x = np.unravel_index(cam.argmax(), cam.shape)
        found.append((1, max(0, x - 14), max(0, y - 14),
                      min(127, x + 14), min(127, y + 14)))
    found.sort(reverse=True)

    out = []
    for _, x0, y0, x1, y1 in found[:3]:
        pad = 3
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(128, x1 + pad), min(128, y1 + pad)
        # 收缩过大的框：以响应质心为中心，限制边长
        if (x1 - x0) > MAX_SPAN * 128 or (y1 - y0) > MAX_SPAN * 128:
            sub = cam[y0:y1, x0:x1]
            cy, cx = ndimage.center_of_mass(sub)
            cx, cy = x0 + cx, y0 + cy
            hw = min(x1 - x0, MAX_SPAN * 128) / 2
            hh = min(y1 - y0, MAX_SPAN * 128) / 2
            x0, x1 = max(0, cx - hw), min(128, cx + hw)
            y0, y1 = max(0, cy - hh), min(128, cy + hh)
        out.append((x0 / 128, y0 / 128, x1 / 128, y1 / 128))
    return out

def _render(orig_rgb, cam, boxes, label, conf):
    size = orig_rgb.size
    base = orig_rgb.resize((DISPLAY, DISPLAY), Image.LANCZOS).convert('RGBA')
    cam_img = Image.fromarray(cam.astype(np.float32) * 255, mode='F') \
                   .resize((DISPLAY, DISPLAY), Image.BILINEAR)
    c = np.asarray(cam_img, dtype=np.float32) / 255.0
    heat = Image.fromarray(_colormap(c), 'RGB').convert('RGBA')
    heat.putalpha(Image.fromarray((c * 255 * 0.9).astype(np.uint8), 'L'))
    overlay = Image.alpha_composite(base, heat).convert('RGB')

    plain = orig_rgb.resize((DISPLAY, DISPLAY), Image.LANCZOS).convert('RGB')
    d = ImageDraw.Draw(plain)
    f = _font(16)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        r = (int(x0 * DISPLAY), int(y0 * DISPLAY), int(x1 * DISPLAY), int(y1 * DISPLAY))
        d.rectangle(r, outline=(220, 40, 40), width=3)
        d.rectangle((r[0], r[1], r[0] + 10, r[1] + 10), fill=(220, 40, 40))
        if k == 0:
            tag = f'{label} {conf*100:.1f}%'
            tw = d.textbbox((0, 0), tag, font=f)[2]
            ty = r[1] - 22 if r[1] > 24 else r[3] + 2
            d.rectangle((r[0], ty, r[0] + tw + 12, ty + 21), fill=(220, 40, 40))
            d.text((r[0] + 6, ty + 1), tag, fill='white', font=f)
    return plain, overlay

def _analyze(image_stream):
    """返回 (scores list, orig_b64, marked_b64, heat_b64, n_boxes)。"""
    model = _get_model()
    im = Image.open(image_stream)
    im.load()
    rgb = im.convert('L').convert('RGB')
    x = transform()(rgb).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    order = probs.argsort(descending=True)
    top = int(order[0]); conf = float(probs[top])
    scores = [(NAMES[CLASSES[i]], float(probs[i]), CLASSES[i] == CLASSES[top])
              for i in order]
    cam = _cam(model, x, top)
    boxes = _boxes(cam)
    marked, overlay = _render(rgb, cam, boxes, NAMES[CLASSES[top]], conf)
    return scores, _to_b64(rgb.resize((DISPLAY, DISPLAY), Image.LANCZOS)), \
           _to_b64(marked), _to_b64(overlay), len(boxes)


def analyze(image_stream):
    with _MODEL_LOCK:
        return _analyze(image_stream)


def select_model(path):
    global _MODEL, _ACTIVE_PATH
    ckpt=load_checkpoint(path)
    model=models.resnet18(weights=None)
    model.fc=torch.nn.Linear(model.fc.in_features,len(CLASSES))
    model.load_state_dict(ckpt['state_dict']); model.eval()
    with _MODEL_LOCK:
        _MODEL=model; _ACTIVE_PATH=path
