#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer
import numpy as np
import eas

from utilities import load_A_js, load_strategies, view


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('name')
    parser.add_argument('game_path', type=Path)
    parser.add_argument('interp_path', type=Path)
    parser.add_argument('strategies_path', nargs='?', type=Path)

    return parser.parse_args()


class State:
    def __init__(self, h):
        self.h = h

    def is_terminal(self):
        return self.h.is_terminal()

    def current_player(self):
        return self.h.player()

    def information_state_string(self):
        return self.h.infoset_desc()

    def legal_actions(self):
        return np.flatnonzero(self.h.action_mask()).tolist()

    def child(self, a):
        h = self.h.clone()

        h.next(a)

        return State(h)

    def returns(self):
        match self.h.winner():
            case None:
                return [0, 0]
            case 0:
                return [1, -1]
            case 1:
                return [-1, 1]


def main():
    args = parse_args()
    A_js = load_A_js(2, args.game_path, args.interp_path)
    xs = load_strategies(2, args.strategies_path)
    writer = Writer(stdout)

    for history in Reader(stdin):
        h = State(getattr(eas, args.name + 'State')())

        writer.write(view(h, history, A_js, xs))


if __name__ == '__main__':
    main()
