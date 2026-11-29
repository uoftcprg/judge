#!/usr/bin/env python3

from argparse import ArgumentParser
from sys import stdin, stdout

from jsonlines import Reader, Writer


def parse_args():
    parser = ArgumentParser()

    return parser.parse_args()


def main():
    parse_args()

    writer = Writer(stdout)

    for trace in Reader(stdin):
        writer.write(trace['returns'])


if __name__ == '__main__':
    main()
