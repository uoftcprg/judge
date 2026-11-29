#!/usr/bin/env python3

from argparse import ArgumentParser
from json import loads
from pathlib import Path
from sys import stdin, stdout

from jpype import JClass, startJVM
from jsonlines import Reader, Writer

from utilities import behave, load_strategies, view

DOMAIN = 'cz.agents.gtlibrary.domain.'
CONFIG = 'cz.agents.gtlibrary.nfg.simalphabeta.SimABConfig'


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('name')
    parser.add_argument('strategies_path', nargs='?', type=Path)

    return parser.parse_args()


def load_game(name):
    info, state, expander, *params = name.split()

    startJVM()

    info = JClass(DOMAIN + info)

    for param in params:
        name, value = param.split('=')

        try:
            value = loads(value)
        except ValueError:
            pass

        setattr(info, name, value)

    info()

    return JClass(DOMAIN + state), JClass(DOMAIN + expander)(JClass(CONFIG)())


def load_sequences(state, expander):
    n = 2
    Sigmas = [{} for _ in range(n)]
    A_js = [{} for _ in range(n)]
    labels = [{} for _ in range(n)]
    hs = [(state(), [0] * n)]

    while hs:
        h, sigmas = hs.pop()

        if h.isGameEnd():
            continue

        A = list(expander.getActions(h))

        if h.isPlayerToMoveNature():
            for a in A:
                hs.append((h.performAction(a), sigmas))
        else:
            i = h.getPlayerToMove().getId()
            j = sigmas[i], h.getISKeyForPlayerToMove().getHash()
            A_j = [
                Sigmas[i].setdefault((j, a.hashCode()), len(Sigmas[i]) + 1)
                for a in A
            ]

            A_js[i].setdefault(j, A_j)

            for a, a_j in zip(A, A_j):
                sigma_primes = sigmas.copy()
                sigma_primes[i] = a_j

                labels[i].setdefault(a_j, str(a))
                hs.append((h.performAction(a), sigma_primes))

    return Sigmas, A_js, labels


class State:
    def __init__(self, expander, Sigmas, A_js, xs, h, sigmas):
        self.expander = expander
        self.Sigmas = Sigmas
        self.A_js = A_js
        self.xs = xs
        self.h = h
        self.sigmas = sigmas

    def decision_point(self):
        i = self.h.getPlayerToMove().getId()

        return i, (self.sigmas[i], self.h.getISKeyForPlayerToMove().getHash())

    def is_terminal(self):
        return self.h.isGameEnd()

    def current_player(self):
        if self.h.isPlayerToMoveNature():
            return -1

        i, _ = self.decision_point()

        if self.xs[i] is None:
            return i
        else:
            return -1

    def chance_outcomes(self):
        A = list(self.expander.getActions(self.h))

        if self.h.isPlayerToMoveNature():
            qs = map(self.h.getProbabilityOfNatureFor, A)

            return enumerate(qs)

        i, j = self.decision_point()
        A_j = [self.Sigmas[i][j, a.hashCode()] for a in A]

        return zip(A_j, behave(self.xs[i], A_j))

    def information_state_string(self):
        _, j = self.decision_point()

        return j

    def legal_actions(self):
        i, j = self.decision_point()

        return self.A_js[i][j]

    def child(self, a):
        A = list(self.expander.getActions(self.h))
        sigmas = self.sigmas

        if self.h.isPlayerToMoveNature():
            b = A[a]
        else:
            i, j = self.decision_point()
            (b,) = [b for b in A if self.Sigmas[i][j, b.hashCode()] == a]
            sigmas = sigmas.copy()
            sigmas[i] = a

        h = self.h.performAction(b)

        return State(self.expander, self.Sigmas, self.A_js, self.xs, h, sigmas)

    def returns(self):
        return list(self.h.getUtilities()[:2])


def main():
    args = parse_args()
    state, expander = load_game(args.name)
    Sigmas, A_js, labels = load_sequences(state, expander)
    xs = load_strategies(2, args.strategies_path)
    writer = Writer(stdout)

    for history in Reader(stdin):
        h = root = State(expander, Sigmas, A_js, xs, state(), [0, 0])
        actions = []

        for label in history:
            if h.h.isPlayerToMoveNature():
                A = list(map(str, expander.getActions(h.h)))

                actions.append(A.index(label))
            else:
                i, _ = h.decision_point()
                A = h.legal_actions()

                actions.append(A[[labels[i][a] for a in A].index(label)])

            h = h.child(actions[-1])

        writer.write(view(root, actions, A_js, xs))


if __name__ == '__main__':
    main()
