# train.py: fine-tune an XLM-R / e5 encoder for Thai sentence ends on a GPU (one logit per token).
# Data (under TN_DATA_DIR, or a Hugging Face dataset TN_DATA_REPO):
#   TN_TRAIN_FILES    tsv, one document per line, sentences separated by tabs
#   TN_SYNTH_FILES    jsonl {"sentences": [...]}, joined with a random separator
#   TN_PARTIAL_FILES  tsv, paragraphs separated by tabs (only paragraph ends known); plus
#                     TN_WIKI_DOCS lines of data/wiki_partial.tsv
#   TN_PSEUDO_FILES   jsonl {"text", "ends", "unknown"} from pseudo_label.py
#   data/dev/*.jsonl  development sets ({"text", "ends"}), scored after every epoch
# The best epoch (mean dev F1) is saved to TN_OUT; TN_OUT_REPO uploads it (private).
import os, sys, json, math, time, random, bisect, getpass, unicodedata

MODEL = os.environ.get("TN_MODEL", "intfloat/multilingual-e5-base")  # or intfloat/multilingual-e5-small
EPOCHS = int(os.environ.get("TN_EPOCHS", "3"))
LR = float(os.environ.get("TN_LR", "3e-5"))
HEAD_LR = float(os.environ.get("TN_HEAD_LR", "1e-4"))
BATCH = int(os.environ.get("TN_BATCH", "32"))
TRAIN_DOCS = int(os.environ.get("TN_TRAIN_DOCS", "0"))  # 0: all
WIKI_DOCS = int(os.environ.get("TN_WIKI_DOCS", "15000"))
DATA_REPO = os.environ.get("TN_DATA_REPO", "")
OUT_REPO = os.environ.get("TN_OUT_REPO", "")
DATA_DIR = os.environ.get("TN_DATA_DIR", "")  # local copy instead of downloading
OUT = os.environ.get("TN_OUT", "sent-model")
WINDOW, MARGIN = 256, 48
SOFT = os.environ.get("TN_SOFT", "") == "1"  # train on the teacher's probabilities in TN_PSEUDO_FILES
TEMP = float(os.environ.get("TN_TEMP", "1.0"))
SEED = 1

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from huggingface_hub import HfApi, hf_hub_download

def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from google.colab import userdata
        t = userdata.get("HF_TOKEN")
        if t:
            return t
    except Exception:
        pass
    return getpass.getpass("Hugging Face token (write access): ").strip()

TOKEN = hf_token() if not DATA_DIR or OUT_REPO else None
dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no GPU!)"
print("device:", dev_name)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); torch.manual_seed(SEED)

def data_file(name):
    if DATA_DIR:
        return os.path.join(DATA_DIR, name)
    return hf_hub_download(DATA_REPO, name, repo_type="dataset", token=TOKEN)

# ---- samples: the same labelling as thai-nlp's Rust trainer ----
def is_punct(c):
    # the benchmark's speech-like form drops Unicode category P
    return unicodedata.category(c).startswith("P")

def doc_text(sents, variant):
    # one space between sentences only where the sentences already hold spaces: in a document whose
    # sentences have none, the added spaces would be the only ones, each at an end
    if variant == 1 and not any(c.isspace() for s in sents for c in s.strip()):
        variant = 0
    text, ends = "", []
    for s in sents:
        if variant == 1:
            s = s.strip()
            if not s:
                continue
            if text:
                text += " "
            text += s
            ends.append(len(text))
        elif variant == 2:
            text += "".join(c for c in s if not c.isspace() and not is_punct(c))
            ends.append(len(text))
        else:
            base = len(text)
            text += s
            ends.append(base + len(s.rstrip()))
    ends = [e for i, e in enumerate(ends) if i == 0 or e != ends[i - 1]]
    last = ends.pop() if ends else None
    return text, ends, last, set()

def partial_text(paras, variant):
    text, ends, unknown = "", [], set()
    paras = [p.strip() for p in paras if p.strip()]
    for k, p in enumerate(paras):
        pending = False
        for c in p:
            drop = (variant == 1 and c.isspace()) or (variant == 2 and (c.isspace() or is_punct(c)))
            if c.isspace():
                pending = True
            if drop:
                continue
            if pending and not c.isspace():
                unknown.add(len(text.rstrip()))
                pending = False
            text += c
        ends.append(len(text.rstrip()))
        if k + 1 < len(paras) and variant == 0:
            text += " "
    last = ends.pop() if ends else None
    return text, ends, last, unknown

def pseudo_text(d, variant):
    # teacher-labelled web text: ends and unknown are character offsets into d["text"]
    text = d["text"]
    soft = d.get("soft") if SOFT else None
    if variant != 2:
        return text, sorted(d["ends"]), None, sorted(d["unknown"]), (sorted((p, z) for p, z in soft) if soft else None)
    cnt, out = [0], []
    for c in text:
        keep = not (c.isspace() or is_punct(c))
        if keep:
            out.append(c)
        cnt.append(cnt[-1] + keep)
    n = cnt[-1]
    m = lambda xs: sorted({cnt[x] for x in xs} - {0, n})
    ms = None
    if soft:
        best = {}
        for p, z in soft:
            q = cnt[p]
            if 0 < q < n:
                best[q] = max(best.get(q, -1e9), z)
        ms = sorted(best.items())
    return "".join(out), m(d["ends"]), None, m(d["unknown"]), ms

def soft_labels(offsets, soft):
    # teacher probabilities: a token gets the highest one among the positions it covers
    pos = [p for p, _ in soft]
    out = []
    for s, e in offsets:
        i = bisect.bisect_right(pos, s)
        z = -1e9
        while i < len(pos) and pos[i] <= e:
            z = max(z, soft[i][1]); i += 1
        out.append(0.0 if z < -50 else 1.0 / (1.0 + math.exp(-z / TEMP)))
    return out

def labels_for(offsets, ends, last, unknown, soft=None):
    if soft is not None:
        return soft_labels(offsets, soft)
    ranged = isinstance(unknown, list)
    out = []
    for s, e in offsets:
        hit = lambda x: s < x <= e
        if last is not None and hit(last):
            out.append(-100)
            continue
        i = bisect.bisect_right(ends, s)
        if i < len(ends) and ends[i] <= e:
            out.append(1)
        elif (ranged and bisect.bisect_right(unknown, s) < len(unknown) and unknown[bisect.bisect_right(unknown, s)] <= e) or (not ranged and e in unknown):
            out.append(-100)
        else:
            out.append(0)
    return out

tok = AutoTokenizer.from_pretrained(MODEL)
BOS, EOS, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

def windows_of(items):
    """items: (text, ends, last, unknown) -> list of (ids, labels) windows."""
    out = []
    for k in range(0, len(items), 2000):
        part = items[k:k + 2000]
        enc = tok([t for t, *_ in part], add_special_tokens=False, return_offsets_mapping=True)
        for (t, ends, last, unk, *soft), ids, offs in zip(part, enc["input_ids"], enc["offset_mapping"]):
            lab = labels_for(offs, ends, last, unk, soft[0] if soft else None)
            w = WINDOW - 2
            for i in range(0, len(ids), w):
                out.append(([BOS] + ids[i:i + w] + [EOS], [-100] + lab[i:i + w] + [-100]))
    return out

def read_tsv(path, limit):
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if l.strip()]
    random.Random(SEED).shuffle(rows)
    return rows[:limit] if limit else rows

t0 = time.time()
docs = []
for f in os.environ.get("TN_TRAIN_FILES", "data/train.tsv").split(","):
    docs += read_tsv(data_file(f), TRAIN_DOCS)
for f in [x for x in os.environ.get("TN_SYNTH_FILES", "").split(",") if x]:
    rng = random.Random(SEED)
    for l in open(data_file(f), encoding="utf-8"):
        ss = json.loads(l)["sentences"]
        sep = rng.choice([" ", " ", "", "\n", "\n\n"])
        docs.append([s + sep for s in ss[:-1]] + ss[-1:])
random.Random(SEED).shuffle(docs)
wiki = read_tsv(data_file("data/wiki_partial.tsv"), WIKI_DOCS)
for f in [x for x in os.environ.get("TN_PARTIAL_FILES", "").split(",") if x]:
    wiki += read_tsv(data_file(f), 0)
items = [doc_text(d, k % 3) for k, d in enumerate(docs)] + [partial_text(p, k % 3) for k, p in enumerate(wiki)]
npseudo = 0
for f in [x for x in os.environ.get("TN_PSEUDO_FILES", "").split(",") if x]:
    for k, l in enumerate(open(data_file(f), encoding="utf-8")):
        items.append(pseudo_text(json.loads(l), 2 if k % 3 == 2 else 0))
        npseudo += 1
print("pseudo-labelled documents:", npseudo)
samples = windows_of(items)
ntok = sum(len(s[0]) for s in samples)
print(f"{len(docs)} documents + {len(wiki)} paragraph documents -> {len(samples)} windows, {ntok} tokens ({time.time()-t0:.0f}s)")

# ---- dev set (ALT validation), scored like thai-nlp's benchmark ----
dev = {}
import glob as _glob
for f in sorted(_glob.glob(os.path.join(DATA_DIR or ".", "data/dev/*.jsonl"))):
    dev[os.path.basename(f)[:-6]] = [json.loads(l) for l in open(f, encoding="utf-8")]
print("dev sets:", ", ".join(dev))

@torch.no_grad()
def token_logits(model, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    n, w = len(ids), WINDOW - 2
    out = [0.0] * n
    start = 0
    while start < n:
        end = min(start + w, n)
        x = torch.tensor([[BOS] + ids[start:end] + [EOS]], device=device)
        with autocast():
            lg = model(input_ids=x).logits[0, 1:-1, 0].float().tolist()
        lo = start if start == 0 else start + MARGIN
        hi = n if end == n else end - MARGIN
        for i in range(lo, hi):
            out[i] = lg[i - start]
        if end == n:
            break
        start = end - 2 * MARGIN
    return offs, out

def nows_len(s):
    return sum(1 for c in s if not c.isspace())

def split_points(offs, lg, thr, win):
    sc = [(-1e30 if s == e else z) for (s, e), z in zip(offs, lg)]
    n = len(sc)
    pts = []
    for i, z in enumerate(sc):
        if z <= thr:
            continue
        if any(sc[j] >= z for j in range(max(0, i - win), i)):
            continue
        if any(sc[j] > z for j in range(i + 1, min(n, i + win + 1))):
            continue
        pts.append(offs[i][1])
    return pts

def evaluate(model, thresholds=(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0), win=4):
    model.eval()
    res = {}
    cache = {v: [(d, token_logits(model, d["text"])) for d in ds] for v, ds in dev.items()}
    for thr in thresholds:
        row = {}
        for v, items_ in cache.items():
            tp = npred = ngold = 0
            for d, (offs, lg) in items_:
                text = d["text"]
                L = nows_len(text)
                gold = {nows_len(text[:e]) for e in d["ends"]} - {0, L}
                pred = {nows_len(text[:p]) for p in split_points(offs, lg, thr, win)} - {0, L}
                tp += len(gold & pred); npred += len(pred); ngold += len(gold)
            P, R = tp / max(npred, 1), tp / max(ngold, 1)
            row[v] = round(200 * P * R / max(P + R, 1e-9), 1)
        res[thr] = row
        print(f"  threshold {thr:+.1f}: mean {sum(row.values())/len(row):5.1f}  " + "  ".join(f"{k} {v:.1f}" for k, v in row.items()), flush=True)
    model.train()
    return res

# ---- training ----
model = AutoModelForTokenClassification.from_pretrained(MODEL, num_labels=1, dtype=torch.float32).to(device)
bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if bf16 else torch.float16
def autocast():
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda")
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not bf16)

head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
body_decay = [p for n, p in model.named_parameters() if not n.startswith("classifier") and p.ndim > 1]
body_nodecay = [p for n, p in model.named_parameters() if not n.startswith("classifier") and p.ndim <= 1]
opt = torch.optim.AdamW([
    {"params": body_decay, "lr": LR, "weight_decay": 0.01},
    {"params": body_nodecay, "lr": LR, "weight_decay": 0.0},
    {"params": head, "lr": HEAD_LR, "weight_decay": 0.0},
])
steps_per_epoch = math.ceil(len(samples) / BATCH)
total = steps_per_epoch * EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
lossf = torch.nn.BCEWithLogitsLoss()

def batches():
    order = list(range(len(samples)))
    random.shuffle(order)
    for k in range(0, len(order), BATCH):
        part = [samples[i] for i in order[k:k + BATCH]]
        m = max(len(ids) for ids, _ in part)
        ids = torch.full((len(part), m), PAD, dtype=torch.long)
        lab = torch.full((len(part), m), -100.0)
        att = torch.zeros((len(part), m), dtype=torch.long)
        for r, (i, l) in enumerate(part):
            ids[r, :len(i)] = torch.tensor(i)
            lab[r, :len(l)] = torch.tensor(l, dtype=torch.float)
            att[r, :len(i)] = 1
        yield ids.to(device), att.to(device), lab.to(device)

print(f"training {MODEL}: {EPOCHS} epochs x {steps_per_epoch} steps, batch {BATCH}, {'bf16' if bf16 else 'fp16'}")
model.train()
history, best, step, t0 = [], None, 0, time.time()
for ep in range(EPOCHS):
    run = 0.0
    for k, (ids, att, lab) in enumerate(batches()):
        with autocast():
            lg = model(input_ids=ids, attention_mask=att).logits[..., 0]
        mask = lab != -100
        loss = lossf(lg.float()[mask], lab[mask])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        step += 1
        run = 0.98 * run + 0.02 * loss.item() if k else loss.item()
        if step % 200 == 0 or step == total:
            el = time.time() - t0
            print(f"epoch {ep+1}/{EPOCHS} step {step}/{total} loss {run:.4f}  {el/60:.1f} min, ~{el/step*(total-step)/60:.0f} min left", flush=True)
    print(f"epoch {ep+1} done, dev F1:")
    res = evaluate(model)
    mean = max(sum(r.values()) / len(r) for r in res.values())
    history.append({"epoch": ep + 1, "dev": {str(k): v for k, v in res.items()}})
    if best is None or mean > best:
        best = mean
        model.save_pretrained(OUT, safe_serialization=True)
        tok.save_pretrained(OUT)
        print(f"  saved (best mean F1 {mean:.1f})")

json.dump({"model": MODEL, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "windows": len(samples),
           "tokens": ntok, "device": dev_name, "history": history}, open(os.path.join(OUT, "results.json"), "w"), indent=1)

if OUT_REPO:
    api = HfApi(token=TOKEN)
    api.create_repo(OUT_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=OUT_REPO, commit_message=f"Fine-tuned {MODEL} for sentence ends")
    print(f"uploaded to https://huggingface.co/{OUT_REPO} (private)")
