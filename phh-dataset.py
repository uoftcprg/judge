#!/usr/bin/env python3

from argparse import ArgumentParser
from copy import deepcopy
from functools import lru_cache
from itertools import chain, combinations, compress, permutations
from math import comb, fsum
from pathlib import Path
from sys import stdout

from jsonlines import Writer
from pokerkit import Card, Deck, HandHistory
import numpy as np

STREETS = 'preflop', 'flop', 'turn', 'river'
SUITS = [str.maketrans('cdhs', ''.join(s)) for s in permutations('cdhs')]


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('-s', '--strengths-path', type=Path)
    parser.add_argument('paths', nargs='+', type=Path)

    return parser.parse_args()


def sort(cards):
    return ''.join(sorted(cards[k:k + 2] for k in range(0, len(cards), 2)))


def load_strengths(path):
    lines = {}

    for street in STREETS:
        a = path / 'hand-strengths/standard' / street
        b = path / 'hand-strengths-squared/standard' / street

        with (
                open(a / 'input.txt') as file,
                open(a / 'output.txt') as file1,
                open(b / 'output.txt') as file2,
        ):
            for line in zip(file, file1, file2):
                lines[sort(line[0].partition(' ')[0].strip('-'))] = line

    @lru_cache(2048)
    def parse(board):
        (_, *holes), xs, ys = map(str.split, lines[board])

        return dict(zip(map(sort, holes), zip(map(float, xs), map(float, ys))))

    def strengths(board, hole):
        for suits in SUITS:
            b = sort(board.translate(suits))
            h = sort(hole.translate(suits))

            if b in lines and h in parse(b):
                return parse(b)[h]

        raise ValueError('unknown cards')

    return strengths


def load_phh(path):
    with open(path, 'rb') as file:
        match path.suffix:
            case '.phh':
                yield HandHistory.load(file)
            case '.phhs':
                yield from HandHistory.load_all(file)
            case _:
                raise ValueError('unknown format')


def returns(h, cards):
    (hand_type,) = h.hand_types
    board = [*h.get_board_cards(0), *cards]
    hands = {}
    us = np.array(h.payoffs, float)

    for i in h.player_indices:
        if h.statuses[i]:
            hands[i] = hand_type.from_game(h.hole_cards[i], board)

    for pot in h.pots:
        hand = max(hands[i] for i in pot.player_indices)
        winners = [i for i in pot.player_indices if hands[i] == hand]
        us[winners] += float(pot.amount) / len(winners)

    return us


def total(h, cards, count):
    deck = sorted(set(h.deck_cards) - set(cards), key=repr)
    us = 0

    for rest in combinations(deck, count):
        us += returns(h, [*cards, *rest])

    return us


def known(h):
    hole_cards = chain.from_iterable(compress(h.hole_cards, h.statuses))

    return not any(card.unknown_status for card in hole_cards)


def surprise(strengths, pairs, pair):
    x = strengths(*pair)
    xs = [strengths(*p) for p in pairs]

    return [x[k] - fsum(y[k] for y in xs) / len(xs) for k in range(2)]


def luck(strengths, e, g, fs):
    A = np.zeros((4, 2, len(e.statuses)))
    deck = sorted(map(repr, Deck.STANDARD))

    if e is not g and known(e):
        pairs = [('', ''.join(hole)) for hole in combinations(deck, 2)]

        for i in e.player_indices:
            hole = ''.join(map(repr, e.hole_cards[i]))
            A[0, :, i] = surprise(strengths, pairs, ('', hole))

        A[0] *= float(e.total_pot_amount)

    for f, cards in fs:
        if f is not g and known(f):
            s = max(1, len(f.board_cards) - 1)
            board = ''.join(map(repr, f.get_board_cards(0)))
            deck = sorted(map(repr, f.deck_cards))
            boards = []

            for rest in combinations(deck, len(cards) // 2):
                boards.append(board + ''.join(rest))

            for i in f.player_indices:
                if f.statuses[i]:
                    hole = ''.join(map(repr, f.hole_cards[i]))
                    pairs = [(b, hole) for b in boards]
                    A[s, :, i] = surprise(
                        strengths,
                        pairs,
                        (board + cards, hole),
                    )

            A[s] *= float(f.total_pot_amount)

    return A


def view(hh, strengths):
    fs = []

    for h, action in hh.state_actions:
        match (action or '').split():
            case ['d', 'dh', *_]:
                e = g = deepcopy(h)
            case [_, 'f' | 'cc' | 'cbr', *_]:
                g = deepcopy(h)
            case ['d', 'db', cards, *_]:
                fs.append((g, cards))

    if h.status:
        raise ValueError('unfinished history')

    payoffs = list(map(float, h.payoffs))
    trace = {'returns': payoffs, 'base': payoffs, 'steps': []}
    count = len(h.board_cards) - len(g.board_cards)

    if count and known(g):
        us = total(g, [], count)
        trace['base'] = (us / comb(len(g.deck_cards), count)).tolist()

    if hh.variant not in ('FT', 'NT'):
        return trace

    for f, cards in fs:
        if f is not g and known(f):
            cards = list(Card.parse(cards))
            count = 5 - len(f.board_cards)
            m = comb(count, len(cards))
            p = comb(len(f.deck_cards), count)
            q = comb(len(f.deck_cards) - len(cards), count - len(cards))
            us = total(f, [], count)
            vs = total(f, cards, count - len(cards))
            outcomes = [
                [q, -1, vs.tolist()],
                [m * p - q, -1, (m * us - vs).tolist()],
            ]

            trace['steps'].append([-1, outcomes, 0])

    if strengths is not None:
        trace['luck'] = luck(strengths, e, g, fs).ravel().tolist()

    return trace


def main():
    args = parse_args()
    strengths = None

    if args.strengths_path is not None:
        strengths = load_strengths(args.strengths_path)

    writer = Writer(stdout)

    for path in args.paths:
        for hh in load_phh(path):
            writer.write(view(hh, strengths))


if __name__ == '__main__':
    main()
