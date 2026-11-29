from functools import cache

from jsonlines import Reader
from scipy.sparse import load_npz
import numpy as np


def load_efg(path):
    with open(path) as file:
        header = file.readline().split()

        if header[:2] != ['p', 'efg']:
            raise ValueError('not UOFTCPRG EFG')

        n = int(header[2])

        for i in range(n):
            for _ in range(int(header[3 + 2 * i])):
                p_j, *A_j, eol = map(int, file.readline().split())

                if eol != 0:
                    raise ValueError('no EOL')

                yield i, p_j, A_j


def load_2p0s_efg_npz(sfps):
    p_js1, sigmas1, p_js2, sigmas2 = np.load(sfps).values()

    for i, (p_js, sigmas) in enumerate([(p_js1, sigmas1), (p_js2, sigmas2)]):
        A_js = [[] for _ in range(p_js.size)]

        for sigma, j in enumerate(sigmas.tolist()):
            A_js[j].append(sigma)

        for p_j, A_j in zip(p_js[1:].tolist(), A_js[1:]):
            yield i, p_j, A_j


def load_sfps(game_path):
    match game_path.suffix:
        case '.efg':
            return load_efg(game_path)
        case '.npz':
            return load_2p0s_efg_npz(game_path)
        case _:
            raise ValueError('unknown format')


def load_A_js(n, game_path, interp_path):
    A_js = [{} for _ in range(n)]

    with open(interp_path) as file:
        sfps = load_sfps(game_path)

        for (i, _, A_j), interp in zip(sfps, Reader(file), strict=True):
            A_js[i][interp['decision_point']] = A_j

    return A_js


def load_efg_us(path):
    with open(path) as file:
        header = file.readline().split()
        n = int(header[2])

        for _ in range(sum(map(int, header[3:-1:2]))):
            file.readline()

        us = np.loadtxt(file).reshape(-1, 2 * n)

    return us[:, :n].astype(int), us[:, n:]


def load_2p0s_efg_npz_us(us):
    U = load_npz(us).tocoo()

    return np.column_stack([U.row, U.col]), np.column_stack([U.data, -U.data])


def load_us(files):
    match files:
        case (efg,):
            return load_efg_us(efg)
        case (_, us):
            return load_2p0s_efg_npz_us(us)
        case _:
            raise ValueError('bad args')


def load_solution(file):
    xs = []

    for line in file:
        match line.split():
            case ['s', '-']:
                xs.append(None)
            case ['s', *x]:
                xs.append(np.array(x, float))

    return xs


def load_strategies(n, path):
    if path is None:
        return [None] * n

    with open(path) as file:
        return load_solution(file)


def behave(x, A_j):
    p = x[A_j]

    if p.sum() > 0:
        return p / p.sum()
    else:
        return np.full(len(A_j), 1 / len(A_j))


def evaluate(v, x, A_j):
    return sum(p * u for p, u in zip(behave(x, A_j), v[A_j]))


def propagate(v, x, sfp):
    for p_j, A_j in reversed(sfp):
        v[p_j] += evaluate(v, x, A_j)

    return v


def condition(x, sfp, sigma):
    rho = np.zeros(x.size)
    rho[sigma] = 1

    for p_j, A_j in sfp:
        if rho[p_j]:
            rho[A_j] = rho[p_j] * behave(x, A_j)

    return rho


def load_values(files, xs, ys):
    sfps = [[] for _ in xs]

    for i, p_j, A_j in load_sfps(files[0]):
        sfps[i].append((p_j, A_j))

    sigmas, us = load_us(files)

    @cache
    def counterfactual(i, *taus):
        w = 1

        for k, tau in enumerate(taus):
            if k == i:
                continue

            if ys[k] is None:
                x = condition(xs[k], sfps[k], tau)
            else:
                x = ys[k]

            w = w * x[sigmas[:, k]]

        vs = []

        for u in us.T:
            vs.append(np.bincount(sigmas[:, i], w * u, xs[i].size))

        return propagate(np.column_stack(vs), xs[i], sfps[i])

    def value(i, A_j, taus):
        taus = taus.copy()
        taus[i] = 0

        return evaluate(counterfactual(i, *taus), xs[i], A_j)

    return value


def estimate(value, steps, base):
    u = np.array(base, float)
    sigmas = [0] * u.size

    for i, A, k in steps:
        if i < 0:
            vs = []

            for _, j, B in A:
                if j < 0:
                    vs.append(np.array(B, float))
                else:
                    vs.append(value(j, B, sigmas))

            u += sum(vs) / sum(p for p, _, _ in A) - vs[k] / A[k][0]
        else:
            sigmas[i] = A[k]

    return u


def luck(value, trace):
    u = np.array(trace['base'], float)

    return np.append(
        u - estimate(value, trace['steps'], u),
        trace.get('luck', []),
    )


def learn(value, path):
    us = []
    As = []

    with open(path) as file:
        for trace in Reader(file):
            us.append(trace['base'])
            As.append(luck(value, trace))

    us = np.array(us)
    As = np.array(As)
    X = As.T @ As / len(As) - np.outer(As.mean(0), As.mean(0))
    y = As.T @ us / len(As) - np.outer(As.mean(0), us.mean(0))

    return np.linalg.lstsq(X, y, rcond=None)[0]


def explore(h, A_js, xs, p):
    if h.is_terminal():
        yield p, h
    elif (i := h.current_player()) < 0:
        for a, q in h.chance_outcomes():
            if q:
                yield from explore(h.child(a), A_js, xs, p * q)
    elif xs[i] is None:
        yield p, h
    else:
        A_j = A_js[i][h.information_state_string()]

        for a, q in zip(h.legal_actions(), behave(xs[i], A_j)):
            if q:
                yield from explore(h.child(a), A_js, xs, p * q)


def summarize(A_js, ps, us):
    outcomes = []

    for (i, j), p in ps.items():
        if i < 0:
            outcomes.append([p, i, us.tolist()])
        else:
            outcomes.append([p, i, A_js[i][j]])

    return outcomes


def view(h, actions, A_js, xs):
    hs = [(h, 1)]
    marks = []
    steps = []

    for a in actions:
        if (i := h.current_player()) >= 0 and xs[i] is None:
            j = h.information_state_string()

            marks.append((i, j, a, h.legal_actions().index(a)))

        h = h.child(a)

    if not h.is_terminal():
        raise ValueError('unfinished history')

    for i, j, a, k in [*marks, (-1, None, None, None)]:
        ps = {}
        us = 0
        gs = []

        for g, w in hs:
            for p, g_prime in explore(g, A_js, xs, w):
                if g_prime.is_terminal():
                    key = -1, None
                    us += p * np.array(g_prime.returns())
                else:
                    key = (
                        g_prime.current_player(),
                        g_prime.information_state_string(),
                    )

                    if key == (i, j):
                        gs.append((g_prime.child(a), p))

                ps[key] = ps.get(key, 0) + p

        outcomes = summarize(A_js, ps, us)

        if len(outcomes) > 1:
            steps.append([-1, outcomes, list(ps).index((i, j))])

        if i >= 0:
            steps.append([i, A_js[i][j], k])

        hs = gs

    return {
        'returns': h.returns(),
        'base': (us / ps[-1, None]).tolist(),
        'steps': steps,
    }
