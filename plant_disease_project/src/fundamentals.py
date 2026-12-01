import numpy as np


def step(z):
    return (z >= 0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def tanh(z):
    return np.tanh(z)


def relu(z):
    return np.maximum(0.0, z)


ACTIVATIONS = {
    'sigmoid': (sigmoid, lambda a: a * (1 - a)),
    'tanh': (tanh, lambda a: 1 - a ** 2),
    'relu': (relu, lambda a: (a > 0).astype(float)),
}


def logic_dataset(kind, repeat=1):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    table = {'AND': [0, 0, 0, 1], 'OR': [0, 1, 1, 1], 'NAND': [1, 1, 1, 0], 'XOR': [0, 1, 1, 0]}
    y = np.array(table[kind], dtype=float)
    return np.tile(X, (repeat, 1)), np.tile(y, repeat)


def two_moons(n=300, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([a, b]) + rng.normal(0, noise, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y


class Perceptron:
    def __init__(self, n_inputs, lr=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.1, n_inputs)
        self.b = 0.0
        self.lr = lr

    def forward(self, X):
        return step(X @ self.w + self.b)

    def predict_proba(self, X):
        return self.forward(X)

    def fit(self, X, y, epochs=50):
        history = []
        for epoch in range(1, epochs + 1):
            errors = 0
            for xi, yi in zip(X, y):
                pred = float(step(np.array([xi @ self.w + self.b]))[0])
                delta = self.lr * (yi - pred)
                self.w = self.w + delta * xi
                self.b = self.b + delta
                errors += int(delta != 0)
            acc = float((self.forward(X) == y).mean())
            history.append({'epoch': epoch, 'errors': errors, 'acc': acc, 'w_norm': float(np.linalg.norm(self.w)), 'b': float(self.b),
                            **{f'w{i}': float(v) for i, v in enumerate(self.w)}})
            if errors == 0:
                break
        return history


class SigmoidNeuron:
    def __init__(self, n_inputs, lr=0.5, loss='bce', seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.5, n_inputs)
        self.b = 0.0
        self.lr = lr
        self.loss_name = loss

    def forward(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict_proba(self, X):
        return self.forward(X)

    def loss(self, X, y):
        a = self.forward(X)
        if self.loss_name == 'bce':
            a = np.clip(a, 1e-9, 1 - 1e-9)
            return float(-np.mean(y * np.log(a) + (1 - y) * np.log(1 - a)))
        return float(np.mean((a - y) ** 2) / 2)

    def gradients(self, X, y):
        a = self.forward(X)
        if self.loss_name == 'bce':
            dz = (a - y) / len(y)
        else:
            dz = (a - y) * a * (1 - a) / len(y)
        return X.T @ dz, dz.sum()

    def fit(self, X, y, epochs=300):
        history = []
        for epoch in range(1, epochs + 1):
            gw, gb = self.gradients(X, y)
            self.w = self.w - self.lr * gw
            self.b = self.b - self.lr * gb
            a = self.forward(X)
            history.append({'epoch': epoch, 'loss': self.loss(X, y), 'acc': float(((a >= 0.5) == y).mean()),
                            'grad_norm': float(np.sqrt((gw ** 2).sum() + gb ** 2)), 'w_norm': float(np.linalg.norm(self.w)), 'b': float(self.b)})
        return history


class ManualMLP:
    def __init__(self, layer_sizes, activation='tanh', lr=0.5, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = list(layer_sizes)
        self.act, self.dact = ACTIVATIONS[activation]
        self.activation = activation
        self.lr = lr
        self.W = []
        self.b = []
        for i in range(len(self.sizes) - 1):
            scale = np.sqrt(2.0 / self.sizes[i]) if activation == 'relu' else np.sqrt(1.0 / self.sizes[i])
            self.W.append(rng.normal(0, scale, (self.sizes[i], self.sizes[i + 1])))
            self.b.append(np.zeros(self.sizes[i + 1]))

    def forward(self, X, cache=False):
        a = X
        activations = [a]
        for i in range(len(self.W) - 1):
            a = self.act(a @ self.W[i] + self.b[i])
            activations.append(a)
        out = sigmoid(a @ self.W[-1] + self.b[-1]).reshape(-1)
        activations.append(out)
        return (out, activations) if cache else out

    def predict_proba(self, X):
        return self.forward(X)

    def loss(self, X, y):
        a = np.clip(self.forward(X), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(a) + (1 - y) * np.log(1 - a)))

    def backward(self, X, y):
        out, acts = self.forward(X, cache=True)
        n = len(y)
        dz = ((out - y) / n).reshape(-1, 1)
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        gW[-1] = acts[-2].T @ dz
        gb[-1] = dz.sum(0)
        da = dz @ self.W[-1].T
        for i in range(len(self.W) - 2, -1, -1):
            dz_i = da * self.dact(acts[i + 1])
            gW[i] = acts[i].T @ dz_i
            gb[i] = dz_i.sum(0)
            da = dz_i @ self.W[i].T
        return gW, gb

    def numerical_gradients(self, X, y, eps=1e-5):
        gW = [np.zeros_like(w) for w in self.W]
        gb = [np.zeros_like(b) for b in self.b]
        for li in range(len(self.W)):
            for idx in np.ndindex(self.W[li].shape):
                old = self.W[li][idx]
                self.W[li][idx] = old + eps
                lp = self.loss(X, y)
                self.W[li][idx] = old - eps
                lm = self.loss(X, y)
                self.W[li][idx] = old
                gW[li][idx] = (lp - lm) / (2 * eps)
            for idx in np.ndindex(self.b[li].shape):
                old = self.b[li][idx]
                self.b[li][idx] = old + eps
                lp = self.loss(X, y)
                self.b[li][idx] = old - eps
                lm = self.loss(X, y)
                self.b[li][idx] = old
                gb[li][idx] = (lp - lm) / (2 * eps)
        return gW, gb

    def fit(self, X, y, epochs=2000, snapshot_every=None, on_snapshot=None):
        history = []
        for epoch in range(1, epochs + 1):
            gW, gb = self.backward(X, y)
            for i in range(len(self.W)):
                self.W[i] -= self.lr * gW[i]
                self.b[i] -= self.lr * gb[i]
            out = self.forward(X)
            row = {'epoch': epoch, 'loss': self.loss(X, y), 'acc': float(((out >= 0.5) == y).mean())}
            for i in range(len(self.W)):
                row[f'grad_norm_L{i + 1}'] = float(np.linalg.norm(gW[i]))
                row[f'weight_norm_L{i + 1}'] = float(np.linalg.norm(self.W[i]))
            history.append(row)
            if snapshot_every and on_snapshot and (epoch == 1 or epoch % snapshot_every == 0 or epoch == epochs):
                on_snapshot(epoch, self)
        return history

    def hidden_activations(self, X):
        _, acts = self.forward(X, cache=True)
        return acts[1:-1]
