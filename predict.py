import hashlib
import io
import argparse, json
from pathlib import Path
import torch
from PIL import Image
from torchvision import models
from train import transform, CLASSES, load_checkpoint

WEIGHT_FILE = Path(__file__).resolve().parent / 'resnet18-strict-augmented.pt'
WEIGHT_PARTS = ('resnet18-weights-part1.bin', 'resnet18-weights-part2.bin')
WEIGHT_SHA256 = 'db31babb02cac9697052e489fb2a62ac7a02f0039618e10d0032db7770d82950'

def checkpoint_exists(path):
    return Path(path).is_file() or (Path(path) == WEIGHT_FILE and all(
        (WEIGHT_FILE.parent / name).is_file() for name in WEIGHT_PARTS))

def predict(image, weights):
    if Path(weights) == WEIGHT_FILE and not WEIGHT_FILE.is_file():
        data = b''.join((WEIGHT_FILE.parent / name).read_bytes() for name in WEIGHT_PARTS)
        if hashlib.sha256(data).hexdigest() != WEIGHT_SHA256:
            raise ValueError('Model files are incomplete or corrupted.')
        weights = io.BytesIO(data)
    ckpt=load_checkpoint(weights)
    model=models.resnet18(weights=None); model.fc=torch.nn.Linear(512,6)
    model.load_state_dict(ckpt['state_dict']); model.eval()
    with Image.open(image) as im, torch.no_grad():
        probs=model(transform()(im.convert('L').convert('RGB')).unsqueeze(0)).softmax(1)[0]
    return {CLASSES[i]:float(probs[i]) for i in probs.argsort(descending=True)}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('--weights',default=str(WEIGHT_FILE)); args=ap.parse_args()
    print(json.dumps(predict(args.image,args.weights),indent=2))
