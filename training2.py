## For character-level language modeling using RNN

import os, io, urllib.request
import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = "input.txt"

def fetch_dataset(url=URL, path=DATA_PATH):
    if not os.path.exists(path):
        print("Downloading dataset...")
        urllib.request.urlretrieve(url, path)
    with io.open(path, "r", encoding="utf-8") as f:
        return f.read()

def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {ch:i for i,ch in enumerate(chars)}
    itos = {i:ch for i,ch in enumerate(chars)}
    return chars, stoi, itos

def one_hot(idx, V):
    v = np.zeros((V,1), dtype=np.float32)
    v[idx] = 1.0
    return v

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e, axis=0, keepdims=True)

class CharRNN:
    def __init__(self, V, H=128, seed=42):
        rng = np.random.default_rng(seed)
        self.V, self.H = V, H
        self.Wxh = (rng.standard_normal((H, V)) * 0.01).astype(np.float32)
        self.Whh = (rng.standard_normal((H, H)) * 0.01).astype(np.float32)
        self.Why = (rng.standard_normal((V, H)) * 0.01).astype(np.float32)
        self.bh  = np.zeros((H,1), dtype=np.float32)
        self.by  = np.zeros((V,1), dtype=np.float32)

    def forward(self, inputs, hprev):
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = hprev
        for t, ix in enumerate(inputs):
            xs[t] = one_hot(ix, self.V)
            hs[t] = np.tanh(self.Wxh @ xs[t] + self.Whh @ hs[t-1] + self.bh)
            ys[t] = self.Why @ hs[t] + self.by
            ps[t] = softmax(ys[t])
        return xs, hs, ys, ps

    def bptt(self, xs, hs, ps, targets):
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh  = np.zeros_like(self.bh)
        dby  = np.zeros_like(self.by)
        dhnext = np.zeros_like(hs[0])
        loss = 0.0
        for t in reversed(range(len(targets))):
            loss += -np.log(ps[t][targets[t],0] + 1e-12)
            dy = ps[t].copy()
            dy[targets[t]] -= 1.0
            dWhy += dy @ hs[t].T
            dby  += dy
            dh = self.Why.T @ dy + dhnext
            dhraw = (1.0 - hs[t] * hs[t]) * dh
            dbh  += dhraw
            dWxh += dhraw @ xs[t].T
            dWhh += dhraw @ hs[t-1].T
            dhnext = self.Whh.T @ dhraw
        for d in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(d, -5.0, 5.0, out=d)
        return loss / len(targets), (dWxh, dWhh, dWhy, dbh, dby)

    def step(self, grads, lr=1e-1):
        dWxh, dWhh, dWhy, dbh, dby = grads
        self.Wxh -= lr * dWxh
        self.Whh -= lr * dWhh
        self.Why -= lr * dWhy
        self.bh  -= lr * dbh
        self.by  -= lr * dby

    def sample(self, seed_ix, length, temperature=1.0):
        h = np.zeros((self.H,1), dtype=np.float32)
        x = one_hot(seed_ix, self.V)
        ixes = []
        for t in range(length):
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            y = self.Why @ h + self.by
            y = y / max(1e-8, temperature)
            p = softmax(y)
            ix = int(np.random.choice(self.V, p=p.ravel()))
            x = one_hot(ix, self.V)
            ixes.append(ix)
        return ixes

def train():
    text = fetch_dataset()
    chars, stoi, itos = build_vocab(text)
    data = np.array([stoi[ch] for ch in text], dtype=np.int32)
    V = len(chars)

    rnn = CharRNN(V=V, H=128, seed=123)
    seq_len = 100
    lr = 0.1
    n_epochs = 3
    smooth_loss = None

    p = 0
    hprev = np.zeros((rnn.H,1), dtype=np.float32)

    N = len(data)
    iters_per_epoch = (N - 1) // seq_len

    for epoch in range(1, n_epochs+1):
        p = 0
        epoch_loss = 0.0
        for it in range(iters_per_epoch):
            if p + seq_len + 1 >= N:
                hprev = np.zeros_like(hprev)
                p = 0
            inputs  = data[p:p+seq_len]
            targets = data[p+1:p+seq_len+1]

            xs, hs, ys, ps = rnn.forward(inputs, hprev)
            loss, grads = rnn.bptt(xs, hs, ps, targets)
            rnn.step(grads, lr=lr)
            epoch_loss += loss
            hprev = hs[seq_len-1]

            if (it+1) % 200 == 0:
                avg = epoch_loss / (it+1)
                print(f"Epoch {epoch} Iter {it+1}/{iters_per_epoch} - avg loss: {avg:.3f}")
        print(f"Epoch {epoch} done. Avg loss: {epoch_loss/iters_per_epoch:.3f}")

        # Sample to gauge quality
        seed_ix = data[0]
        sample_ix = rnn.sample(seed_ix, length=300, temperature=0.8)
        txt = "".join(itos[i] for i in sample_ix)
        print("\nSAMPLE -----(temp=0.8)\n" + txt[:1000] + "\nEND SAMPLE ------\n")

if __name__ == "__main__":
    train()
