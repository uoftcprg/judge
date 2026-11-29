#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer
import numpy as np
import pygambit as gbt

from utilities import load_A_js, load_strategies, view


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('name')
    parser.add_argument('game_path', type=Path)
    parser.add_argument('interp_path', type=Path)
    parser.add_argument('strategies_path', nargs='?', type=Path)

    return parser.parse_args()


class State:
    def __init__(self, gamma, h):
        self.gamma = gamma
        self.h = h

    def is_terminal(self):
        return self.h.is_terminal

    def current_player(self):
        if self.h.player.is_chance:
            return -1
        else:
            return self.h.player.number

    def chance_outcomes(self):
        return [(a.label, float(a.prob)) for a in self.h.infoset.actions]

    def information_state_string(self):
        return self.h.infoset.number

    def legal_actions(self):
        return [a.label for a in self.h.infoset.actions]

    def child(self, a):
        return State(self.gamma, self.h.children[a])

    def returns(self):
        h = self.h
        path = []

        while h is not None:
            path.append(h)

            h = h.parent

        us = np.zeros(len(self.gamma.players))

        for h in reversed(path):
            if h.outcome:
                us = us + [float(h.outcome[i]) for i in self.gamma.players]

        return us.tolist()


def main():
    args = parse_args()
    gamma = gbt.catalog.load(args.name)
    n = len(gamma.players)
    A_js = load_A_js(n, args.game_path, args.interp_path)
    xs = load_strategies(n, args.strategies_path)
    writer = Writer(stdout)

    for history in Reader(stdin):
        writer.write(view(State(gamma, gamma.root), history, A_js, xs))


if __name__ == '__main__':
    main()
