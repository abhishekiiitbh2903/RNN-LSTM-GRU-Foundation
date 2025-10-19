import numpy as np
import pickle
from math import ceil

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def dsigmoid(y):
    return y * (1 - y)

def dtanh(y):
    return 1 - y**2


# Adam Optimizer
class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params.keys():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# LSTM Implementation
class LSTM:
    def __init__(self, input_size, hidden_size):
        self.in_size = input_size
        self.h_size = hidden_size
        limit = np.sqrt(1 / (input_size + hidden_size))
        self.W = np.random.uniform(-limit, limit, (4 * hidden_size, input_size + hidden_size))
        self.b = np.zeros((4 * hidden_size, 1))
        self.Wy = np.random.randn(1, hidden_size) * 0.1
        self.by = np.zeros((1, 1))

    def zero_state(self, batch_size):
        return np.zeros((self.h_size, batch_size)), np.zeros((self.h_size, batch_size))

    def forward(self, x_seq, h_prev=None, c_prev=None):
        T = len(x_seq)
        batch = x_seq[0].shape[1]
        if h_prev is None:
            h_prev = np.zeros((self.h_size, batch))
        if c_prev is None:
            c_prev = np.zeros((self.h_size, batch))
        hs, cs, ys, gates = [], [], [], []
        h, c = h_prev, c_prev
        for t in range(T):
            x = x_seq[t]
            concat = np.vstack([x, h])
            z = self.W.dot(concat) + self.b
            i = sigmoid(z[0*self.h_size:1*self.h_size])
            f = sigmoid(z[1*self.h_size:2*self.h_size])
            o = sigmoid(z[2*self.h_size:3*self.h_size])
            g = np.tanh(z[3*self.h_size:4*self.h_size])
            c = f * c + i * g
            h = o * np.tanh(c)
            y = self.Wy.dot(h) + self.by
            hs.append(h.copy())
            cs.append(c.copy())
            ys.append(y.copy())
            gates.append((i, f, o, g, concat))
        cache = {"hs": hs, "cs": cs, "ys": ys, "gates": gates, "h_prev": h_prev, "c_prev": c_prev}
        return ys, (h, c), cache

    def backward(self, dY_seq, cache):
        hs = cache["hs"]
        cs = cache["cs"]
        gates = cache["gates"]
        h_prev = cache["h_prev"]
        c_prev = cache["c_prev"]
        T = len(dY_seq)
        batch = dY_seq[0].shape[1]

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dWy = np.zeros_like(self.Wy)
        dby = np.zeros_like(self.by)

        dh_next = np.zeros((self.h_size, batch))
        dc_next = np.zeros((self.h_size, batch))

        for t in reversed(range(T)):
            dy = dY_seq[t]
            h = hs[t]
            c = cs[t]
            i, f, o, g, concat = gates[t]

            dWy += dy.dot(h.T)
            dby += np.sum(dy, axis=1, keepdims=True)

            dh = self.Wy.T.dot(dy) + dh_next
            do = dh * np.tanh(c)
            dc = dh * o * dtanh(np.tanh(c)) + dc_next

            di = dc * g
            dg = dc * i
            df = dc * (cs[t-1] if t > 0 else c_prev)
            dcp = dc * f

            di_raw = di * (i * (1 - i))
            df_raw = df * (f * (1 - f))
            do_raw = do * (o * (1 - o))
            dg_raw = dg * (1 - g * g)

            dz = np.vstack([di_raw, df_raw, do_raw, dg_raw])
            dW += dz.dot(concat.T)
            db += np.sum(dz, axis=1, keepdims=True)
            dconcat = self.W.T.dot(dz)
            dh_next = dconcat[self.in_size:, :]
            dc_next = dcp

        grads = {
            "W": dW / batch / T,
            "b": db / batch / T,
            "Wy": dWy / batch / T,
            "by": dby / batch / T
        }
        return grads

    @property
    def params(self):
        return {"W": self.W, "b": self.b, "Wy": self.Wy, "by": self.by}

# Dataset
def gen_sine_dataset(seq_len=50, num_seqs=200, noise=0.05):
    X, Y = [], []
    for _ in range(num_seqs):
        start = np.random.rand() * 2 * np.pi
        xs = np.linspace(start, start + 6.0, seq_len + 1)
        s = np.sin(xs)
        s += np.random.randn(*s.shape) * noise
        x_seq = [np.array([[v]]) for v in s[:-1]]
        y_seq = [np.array([[v]]) for v in s[1:]]
        X.append(x_seq)
        Y.append(y_seq)
    return X, Y


# Training
def train_run(hidden_size=64, lr=1e-2, epochs=20, batch_size=16, print_every=2, seed=None):
    if seed is not None:
        np.random.seed(seed)
    input_size = 1
    model = LSTM(input_size, hidden_size)
    opt = Adam(model.params, lr=lr)

    X, Y = gen_sine_dataset(seq_len=40, num_seqs=400, noise=0.03)
    N = len(X)
    steps_per_epoch = ceil(N / batch_size)
    losses = []

    for ep in range(epochs):
        perm = np.random.permutation(N)
        epoch_loss = 0.0
        for s in range(0, N, batch_size):
            batch_idx = perm[s:s+batch_size]
            seq_len = len(X[0])
            x_batch, y_batch = [], []
            for t in range(seq_len):
                x_batch.append(np.concatenate([X[i][t] for i in batch_idx], axis=1))
                y_batch.append(np.concatenate([Y[i][t] for i in batch_idx], axis=1))
            ys, _, cache = model.forward(x_batch)
            dY, loss = [], 0.0
            for t in range(seq_len):
                diff = ys[t] - y_batch[t]
                loss += 0.5 * np.mean(diff * diff)
                dY.append(diff / len(batch_idx))
            epoch_loss += loss
            grads = model.backward(dY, cache)

            # gradient clipping
            max_norm = 1.0
            total_norm = np.sqrt(sum(np.sum(g*g) for g in grads.values()))
            if total_norm > max_norm:
                for k in grads:
                    grads[k] *= (max_norm / (total_norm + 1e-6))

            opt.step(model.params, grads)

        avg_loss = epoch_loss / steps_per_epoch
        losses.append(avg_loss)
        if (ep + 1) % print_every == 0 or ep == 0 or ep == epochs - 1:
            print(f"Epoch {ep+1}/{epochs}  avg_loss={avg_loss:.6f}")

    return model, losses


def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump({"W": model.W, "b": model.b, "Wy": model.Wy, "by": model.by}, f)


def run_experiment(run_id, seed=None):
    print("=" * 40)
    print(f"Run {run_id} starting (seed={seed})")
    model, losses = train_run(hidden_size=64, lr=8e-3, epochs=12, batch_size=32, print_every=3, seed=seed)
    save_model(model, f"lstm_model_run{run_id}.pkl")
    print(f"Run {run_id} finished. Final loss: {losses[-1]:.6f}")
    print("=" * 40)
    return losses


if __name__ == "__main__":
    seeds = [123, 999, 2025]
    all_losses = []
    for i, sd in enumerate(seeds, 1):
        losses = run_experiment(i, seed=sd)
        all_losses.append(losses)
    print("\nSummary of final losses for the three runs:")
    for i, L in enumerate(all_losses, 1):
        print(f" Run {i}: final loss = {L[-1]:.6f}")
