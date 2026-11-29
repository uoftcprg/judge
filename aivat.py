#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer

from utilities import estimate, load_solution, load_values


def parse_args():
    parser = ArgumentParser(
        usage='%(prog)s [-h] (efg | sfps us) solution strategies',
    )

    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('solution_path', type=Path)
    parser.add_argument('strategies_path', type=Path)

    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.solution_path) as file:
        xs = load_solution(file)

    with open(args.strategies_path) as file:
        ys = load_solution(file)

    value = load_values(args.files, xs, ys)
    writer = Writer(stdout)

    for trace in Reader(stdin):
        u = estimate(value, trace['steps'], trace['base'])

        writer.write(u.tolist())


if __name__ == '__main__':
    main()
