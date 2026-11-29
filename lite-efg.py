#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer
import numpy as np

from utilities import load_A_js, load_strategies, view


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('name', type=Path)
    parser.add_argument('game_path', type=Path)
    parser.add_argument('interp_path', type=Path)
    parser.add_argument('strategies_path', nargs='?', type=Path)

    return parser.parse_args()


def load_game(path):
    nodes = {}
    infosets = {}

    with open(path) as file:
        for line in file:
            match line.split():
                case ['node', h, *tokens]:
                    nodes[h] = tokens
                case ['infoset', j, 'nodes', *hs]:
                    for h in hs:
                        infosets[h] = j

    return nodes, infosets


class State:
    def __init__(self, nodes, infosets, h):
        self.nodes = nodes
        self.infosets = infosets
        self.h = h

    def is_terminal(self):
        return self.nodes[self.h][0] == 'leaf'

    def current_player(self):
        match self.nodes[self.h]:
            case ['chance', *_]:
                return -1
            case ['player', i, *_]:
                return int(i) - 1

    def chance_outcomes(self):
        _, _, *A = self.nodes[self.h]
        A, qs = zip(*(a.rsplit('=', 1) for a in A))
        qs = np.array(qs, float)

        return zip(A, qs / qs.sum())

    def information_state_string(self):
        return self.infosets.get(self.h, self.h)

    def legal_actions(self):
        _, _, _, *A = self.nodes[self.h]

        return A

    def child(self, a):
        match self.nodes[self.h]:
            case ['chance', *_]:
                h = f'{self.h.rstrip("/")}/C:{a}'
            case ['player', i, *_]:
                h = f'{self.h.rstrip("/")}/P{i}:{a}'

        return State(self.nodes, self.infosets, h)

    def returns(self):
        _, _, *us = self.nodes[self.h]

        return [float(u.split('=')[1]) for u in us]


def main():
    args = parse_args()
    nodes, infosets = load_game(args.name)
    A_js = load_A_js(2, args.game_path, args.interp_path)
    xs = load_strategies(2, args.strategies_path)
    writer = Writer(stdout)

    for history in Reader(stdin):
        writer.write(view(State(nodes, infosets, '/'), history, A_js, xs))


if __name__ == '__main__':
    main()
