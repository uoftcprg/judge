#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer

from utilities import estimate, learn, load_solution, load_values, luck


def parse_args():
    parser = ArgumentParser(
        usage='%(prog)s [-h] [(efg | sfps us) solution | traces]',
    )

    parser.add_argument('paths', nargs='*', type=Path)

    return parser.parse_args()


def main():
    args = parse_args()
    value = None
    theta = None

    match args.paths:
        case []:
            pass
        case [traces_path]:
            theta = learn(value, traces_path)
        case [*files, solution_path]:
            with open(solution_path) as file:
                xs = load_solution(file)

            value = load_values(files, xs, [None] * len(xs))

    writer = Writer(stdout)

    for trace in Reader(stdin):
        if theta is None:
            u = estimate(value, trace['steps'], trace['base'])
        else:
            u = trace['base'] - luck(value, trace) @ theta

        writer.write(u.tolist())


if __name__ == '__main__':
    main()
