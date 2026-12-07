"""NEU-CLS ResNet18: fixed stratified split, validation selection, held-out test."""
import argparse, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent
CLASSES = ['Cr', 'In', 'Pa', 'PS', 'RS', 'Sc']
BATCH_SIZE = 32
def transform(augment=False):
    ops = [T.Resize((128, 128))]
    if augment:
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])

class Images(Dataset):
    def __init__(self, rows, augment=False):
        self.rows, self.tf = rows, transform(augment)
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(ROOT / row['path']) as im:
            return self.tf(im.convert('RGB')), row['label']

def prepare(seed):
    rows, hashes, duplicates = [], {}, []
    for label, name in enumerate(CLASSES):
        files = sorted(p for p in (ROOT/'data').rglob('*') if p.is_file() and p.suffix.lower() in ['.bmp','.png','.jpg'] and p.stem.split('_')[0].lower() == name.lower())
        if len(files) != 300:
            raise ValueError(f'{name}: expected 300 images, found {len(files)}; download/extract complete NEU-CLS first')
        unique = []
        for p in files:
            with Image.open(p) as im:
                im.load()
                if im.size != (200,200): raise ValueError(f'Unexpected dimensions: {p}')
                digest = hashlib.sha256(im.convert('L').tobytes()).hexdigest()
            path = p.relative_to(ROOT).as_posix()
            if digest in hashes:
                previous = hashes[digest]
                if previous['label'] != label:
                    raise ValueError(f'Identical images have conflicting labels: {previous["path"]} and {path}')
                duplicates.append(dict(removed=path, kept=previous['path'], sha256=digest))
                continue
            record = dict(path=path,label=label,sha256=digest)
            hashes[digest] = record
            unique.append(record)
        random.Random(seed + label).shuffle(unique)
        train_end = round(.70 * len(unique))
        val_end = train_end + round(.15 * len(unique))
        for i, record in enumerate(unique):
            record['split'] = 'train' if i < train_end else 'val' if i < val_end else 'test'
            rows.append(record)
    return rows, duplicates

def metrics(model, loader, device, predictions=None):
    model.eval(); cm = torch.zeros(6,6,dtype=torch.int64); loss_sum = 0; count = 0
    with torch.no_grad():
        for x,y in loader:
            logits = model(x.to(device))
            loss_sum += torch.nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
            count += len(y)
            pred = logits.argmax(1).cpu()
            cm += torch.bincount(y*6+pred,minlength=36).reshape(6,6)
            if predictions is not None:
                predictions.extend(pred.tolist())
    c=cm.float(); f1=2*c.diag()/(c.sum(0)+c.sum(1)).clamp_min(1)
    return dict(loss=loss_sum / max(count, 1), accuracy=float(c.diag().sum()/c.sum()),macro_f1=float(f1.mean()),per_class_f1=f1.tolist(),confusion_matrix=cm.tolist())

def load_checkpoint(path, device='cpu'):
    # Older local runs stored the torch version as a TorchVersion string subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path,map_location=device,weights_only=True)

def evaluate_saved(out, device):
    rows = json.loads((out/'split.json').read_text(encoding='utf-8'))
    checkpoint = load_checkpoint(out/'best.pt', device)
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    test_data = Images([row for row in rows if row['split']=='test'])
    loader = DataLoader(test_data,batch_size=32,num_workers=0)
    predictions = []
    result = metrics(model,loader,device,predictions)
    result['selected_epoch'] = checkpoint['epoch']
    records = [dict(path=row['path'],actual=CLASSES[row['label']],prediction=CLASSES[pred])
               for row,pred in zip(test_data.rows,predictions,strict=True)]
    (out/'test_predictions.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (out/'test_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('TEST',json.dumps(result),flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--augment', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--require-cuda', action='store_true')
    ap.add_argument('--live-monitor', action='store_true', help='Emit live batch counts and report test metrics per epoch.')
    ap.add_argument('--split-manifest', type=Path)
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--batch-size', type=int, choices=[8, 16, 32, 64], default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--optimizer', choices=['AdamW', 'Adam', 'SGD'], default='AdamW')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if not 0 < a.lr <= 0.1 or not 0 <= a.weight_decay <= 1:
        ap.error("Invalid learning rate or weight decay")
    if a.epochs < 1:
        ap.error('--epochs must be at least 1')
    torch.set_num_threads(4); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if a.require_cuda and device != 'cuda':
        ap.error('CUDA is unavailable. Install a CUDA build of PyTorch before training.')
    gpu = torch.cuda.get_device_name(0) if device == 'cuda' else None
    if gpu:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    print(f'Device: {gpu or device}; torch={torch.__version__}; CUDA build={torch.version.cuda}', flush=True)
    out=a.output_dir or ROOT/'runs'/('augmented' if a.augment else 'baseline')
    if a.evaluate:
        evaluate_saved(out,device)
        return
    model=models.resnet18(weights=None if a.resume else models.ResNet18_Weights.DEFAULT)
    model.fc=torch.nn.Linear(model.fc.in_features,6); model.to(device)
    opt=getattr(torch.optim, a.optimizer)(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    if a.smoke:
        x=torch.rand(2,3,128,128,device=device); y=torch.tensor([0,1],device=device)
        loss=torch.nn.functional.cross_entropy(model(x),y); loss.backward(); opt.step()
        print(json.dumps(dict(status='synthetic forward/backward passed; NOT dataset training',loss=loss.item(),device=device,torch=torch.__version__,python=sys.version))); return
    rows, duplicates=prepare(a.seed)
    if a.split_manifest:
        by_path = {row['path']: row for row in rows}
        manifest = json.loads(a.split_manifest.read_text(encoding='utf-8'))
        seen = set()
        for entry in manifest:
            known = by_path[entry['path']]
            if (entry['path'] in seen or entry['sha256'] != known['sha256']
                    or entry['label'] != known['label']
                    or entry['split'] not in ('train','val','test')):
                ap.error(f'Invalid split entry: {entry}')
            seen.add(entry['path'])
        if {(row['split'],row['label']) for row in manifest} != {
                (s,l) for s in ('train','val','test') for l in range(len(CLASSES))}:
            ap.error('Every split must contain all six labels.')
        rows = manifest
    out.mkdir(parents=True,exist_ok=True)
    (out/'split.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    (out/'duplicates.json').write_text(json.dumps(duplicates,indent=2),encoding='utf-8')
    loaders={s:DataLoader(Images([r for r in rows if r['split']==s],a.augment and s=='train'),batch_size=a.batch_size,shuffle=s=='train',num_workers=0,generator=torch.Generator().manual_seed(a.seed)) for s in ['train','val']}
    if a.live_monitor:
        loaders['test'] = DataLoader(Images([r for r in rows if r['split'] == 'test']), batch_size=a.batch_size)
    config=dict(seed=a.seed,epochs=a.epochs,augment=a.augment,device=device,
                gpu=gpu,cuda=torch.version.cuda,torch=str(torch.__version__),
                torchvision=str(torchvision.__version__),python=sys.version.split()[0],
                classes=CLASSES,image_size=128,lr=a.lr,batch_size=a.batch_size,optimizer=a.optimizer,weight_decay=a.weight_decay,pretrained='ImageNet ResNet18',
                selection='validation macro F1',
                split_policy='provided manifest' if a.split_manifest else 'random stratified')
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    best=-1; history=[]; first_epoch=0
    if a.resume:
        saved = load_checkpoint(out/'checkpoint.pt')
        if saved['config'] != config:
            ap.error('Resume configuration must match checkpoint')
        model.load_state_dict(saved['state_dict'])
        opt.load_state_dict(saved['optimizer'])
        history = saved['history']; first_epoch = saved['epoch']; best = saved['best']
        random.setstate(saved['python_rng'])
        np.random.set_state((saved['numpy_rng'][0], np.array(saved['numpy_rng'][1],dtype=np.uint32), *saved['numpy_rng'][2:]))
        torch.set_rng_state(saved['torch_rng'])
        if device == 'cuda': torch.cuda.set_rng_state_all(saved['cuda_rng'])
        loaders['train'].generator.set_state(saved['loader_rng'])
        for record in history: print(json.dumps(record), flush=True)
    train_loader = loaders['train']
    for epoch in range(first_epoch, a.epochs):
        model.train()
        total = 0
        seen_images = 0; correct = 0
        for batch, (x, y) in enumerate(train_loader, start=1):
            batch_images = len(y)
            opt.zero_grad()
            logits = model(x.to(device))
            loss = torch.nn.functional.cross_entropy(logits,y.to(device))
            loss.backward(); opt.step(); total+=loss.item()*batch_images
            correct += int((logits.argmax(1).cpu() == y).sum())
            seen_images += batch_images
            if a.live_monitor:
                progress = dict(epoch=epoch + 1, batch=batch, batches=len(train_loader),
                                batch_images=batch_images, seen_images=seen_images,
                                total_images=len(train_loader.dataset))
                print('BATCH', json.dumps(progress), flush=True)
        val=metrics(model,loaders['val'],device)
        if val['macro_f1']>best:
            best=val['macro_f1']
            pending=out/'best.pt.tmp'
            torch.save(dict(state_dict=model.state_dict(),config=config,epoch=epoch+1),pending)
            pending.replace(out/'best.pt')
        record = dict(epoch=epoch + 1, train_loss=total / seen_images, train_accuracy=correct / seen_images, validation=val)
        if a.live_monitor:
            record.update(train_images=seen_images, batches=len(train_loader), last_batch_images=batch_images,
                          test_preview=metrics(model, loaders['test'], device))
        history.append(record)
        print(json.dumps(record), flush=True)
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        rng = np.random.get_state()
        checkpoint = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(), config=config,
                          epoch=epoch+1, best=best, history=history, python_rng=random.getstate(),
                          numpy_rng=(rng[0],rng[1].tolist(),*rng[2:]), torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else [],
                          loader_rng=train_loader.generator.get_state())
        pending=out/'checkpoint.pt.tmp'
        torch.save(checkpoint,pending);pending.replace(out/'checkpoint.pt')
        if (out/'stop.request').exists():
            print('STOPPED', flush=True)
            return
    evaluate_saved(out,device)

if __name__=='__main__': main()
