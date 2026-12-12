"""Kaggle kernel for FA23-BCS-129.

Mode A (no model.pt found in the checkpoint dataset): fine-tune an
ImageNet-pretrained ResNet-50 on all of train.txt (first run / Part I).
Mode B (model.pt found): load it and train 5 more epochs on the new batch rows
plus 30,000 random images from train.txt, then evaluate on test.txt.

Outputs (in /kaggle/working): model.pt, metrics.json, classes.json, run_info.json
"""
import os, csv, json, time, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch, torch.nn as nn, torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image

BUILD_TAG = "__BUILD__"          # Jenkins replaces this with $BUILD_NUMBER
STUDENT = "FA23-BCS-129"
SEED = 1721941055
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
FIRST_EPOCHS = 12                # first run (Mode A)
RETRAIN_EPOCHS = 5               # Mode B
EXTRA_TRAIN = 30000              # random train.txt images mixed into a retrain
BS = 128
OUT = "/kaggle/working"
TMP = "/tmp"


# ---- identical logic to split.py (Appendix A) ------------------------------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved
# -----------------------------------------------------------------------------


def scan_inputs():
    food = model_path = prev_metrics = None
    csvs = []
    for dp, dn, fn in os.walk("/kaggle/input"):
        dn[:] = [d for d in dn if d not in ("images", "__MACOSX")]
        if os.path.basename(dp) == "meta" and "classes.txt" in fn and food is None:
            food = os.path.dirname(dp)
        if "model.pt" in fn and model_path is None:
            model_path = os.path.join(dp, "model.pt")
        if "metrics.json" in fn and prev_metrics is None:
            prev_metrics = os.path.join(dp, "metrics.json")
        for f in fn:
            if f.lower().endswith(".csv"):
                csvs.append(os.path.join(dp, f))
    return food, model_path, prev_metrics, csvs


n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, flush=True)
for i in range(n_gpu):
    print("  gpu", i, torch.cuda.get_device_name(i), flush=True)
if n_gpu == 0:
    raise SystemExit("No GPU available")

ROOT, MODEL_IN, PREV_METRICS, CSVS = scan_inputs()
assert ROOT, "Food-101 not found under /kaggle/input"
print("food root:", ROOT)
print("checkpoint:", MODEL_IN)

classes = sorted(l.strip() for l in open(f"{ROOT}/meta/classes.txt") if l.strip())
c2i = {c: i for i, c in enumerate(classes)}
json.dump(classes, open(f"{OUT}/classes.json", "w"))

train_ids, test_ids, _ = split(SEED, ROOT, TRAIN_FRAC, TEST_FRAC)
print("train", len(train_ids), "test", len(test_ids), flush=True)
test_set = set(test_ids)
lab = lambda cid: c2i[cid.split("/")[0]]

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)),
                      T.RandomHorizontalFlip(), T.ToTensor(), norm])
tf_test = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])   # same as the web app


class Items(Dataset):
    def __init__(self, items, tf): self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        cid, y = self.items[i]
        return self.tf(Image.open(f"{ROOT}/images/{cid}.jpg").convert("RGB")), y


def warm(ids):
    def rd(i):
        with open(f"{ROOT}/images/{i}.jpg", "rb") as f: f.read()
    t = time.time()
    with ThreadPoolExecutor(64) as ex: list(ex.map(rd, ids))
    print("cache warmed:", len(ids), "files in", round(time.time() - t), "s", flush=True)


retrain = MODEL_IN is not None
random.seed(int(BUILD_TAG) if BUILD_TAG.isdigit() else 0)

if retrain:
    batch, skipped = [], 0
    for p in sorted(CSVS):
        with open(p, newline="") as f:
            r = csv.DictReader(f)
            if not r.fieldnames or "image_id" not in r.fieldnames or "label" not in r.fieldnames:
                continue
            for row in r:
                iid, lb = row["image_id"].strip(), row["label"].strip()
                if lb not in c2i or iid in test_set or not os.path.exists(f"{ROOT}/images/{iid}.jpg"):
                    skipped += 1; continue
                batch.append((iid, c2i[lb]))      # class always comes from the label column
    extra = random.sample(train_ids, min(EXTRA_TRAIN, len(train_ids)))
    train_items = batch + [(i, lab(i)) for i in extra]
    epochs, max_lr = RETRAIN_EPOCHS, 1e-4
    print(f"RETRAIN: batch rows={len(batch)} skipped={skipped} extra={len(extra)} "
          f"total={len(train_items)}", flush=True)
    assert len(batch) > 0, "no usable rows found in the batch CSV"
else:
    train_items = [(i, lab(i)) for i in train_ids]
    epochs, max_lr = FIRST_EPOCHS, 1e-3
    print("FIRST RUN: training from ImageNet weights on all of train.txt", flush=True)

warm([c for c, _ in train_items] + test_ids)

train_dl = DataLoader(Items(train_items, tf_train), BS, shuffle=True, num_workers=4,
                      pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
test_dl = DataLoader(Items([(i, lab(i)) for i in test_ids], tf_test), BS, shuffle=False,
                     num_workers=4, pin_memory=True)

model = torchvision.models.resnet50(weights=None if retrain else "IMAGENET1K_V2")
model.fc = nn.Linear(2048, len(classes))
if retrain:
    model.load_state_dict(torch.load(MODEL_IN, map_location="cpu"))
model = nn.DataParallel(model.cuda())

opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                            steps_per_epoch=len(train_dl))
scaler = torch.amp.GradScaler("cuda")
crit = nn.CrossEntropyLoss(label_smoothing=0.1)


def evaluate():
    model.eval(); ok = n = 0
    with torch.no_grad(), torch.autocast("cuda"):
        for x, y in test_dl:
            p = model(x.cuda()).argmax(1).cpu()
            ok += (p == y).sum().item(); n += len(y)
    return ok / n


epoch_times = []
t0 = time.time()
for ep in range(epochs):
    model.train(); te = time.time()
    for x, y in train_dl:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
    epoch_times.append(round(time.time() - te, 1))
    print(f"epoch {ep+1}/{epochs} loss {loss.item():.3f} time {epoch_times[-1]}s", flush=True)

minutes = (time.time() - t0) / 60
acc = evaluate()
total_minutes = (time.time() - t0) / 60
print("GPUs:", n_gpu, "accuracy:", acc, "train minutes:", round(minutes, 1),
      "total minutes:", round(total_minutes, 1), flush=True)

if retrain and PREV_METRICS:
    prev = json.load(open(PREV_METRICS))
    gpus, tmin = prev.get("gpus", n_gpu), prev.get("train_minutes", round(minutes, 1))
else:
    gpus, tmin = n_gpu, round(minutes, 1)

torch.save(model.module.state_dict(), f"{OUT}/model.pt")
json.dump({"accuracy": round(acc, 4), "model_version": "pending",
           "trained_on_batch": "pending", "gpus": gpus, "train_minutes": tmin,
           "student_id": STUDENT}, open(f"{OUT}/metrics.json", "w"))
json.dump({"build": BUILD_TAG, "mode": "retrain" if retrain else "first",
           "gpus_this_run": n_gpu, "epoch_times": epoch_times,
           "total_minutes": round(total_minutes, 1)}, open(f"{OUT}/run_info.json", "w"))
print("done", flush=True)
