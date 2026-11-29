#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer
from pyspiel import load_game

from utilities import load_A_js, load_strategies, view


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('name')
    parser.add_argument('game_path', type=Path)
    parser.add_argument('interp_path', type=Path)
    parser.add_argument('strategies_path', nargs='?', type=Path)

    return parser.parse_args()


def main():
    args = parse_args()
    gamma = load_game(args.name)
    n = gamma.num_players()
    A_js = load_A_js(n, args.game_path, args.interp_path)
    xs = load_strategies(n, args.strategies_path)
    writer = Writer(stdout)

    for history in Reader(stdin):
        h = gamma.new_initial_state()
        actions = []

        for action in history:
            actions.append(h.string_to_action(action))
            h.apply_action(actions[-1])

        writer.write(view(gamma.new_initial_state(), actions, A_js, xs))


if __name__ == '__main__':
    main()
