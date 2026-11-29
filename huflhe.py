#!/usr/bin/env python3

from argparse import ArgumentParser
from copy import deepcopy
from itertools import combinations
from math import comb
from pathlib import Path
from sys import stdin, stdout

from jsonlines import Reader, Writer
from pokerkit import (
    Automation,
    BoardDealing,
    CheckingOrCalling,
    CompletionBettingOrRaisingTo,
    Folding,
)
import pokerkit as pk

from utilities import load_A_js, load_strategies, view

AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.RUNOUT_COUNT_SELECTION,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)
ACTIONS = {'f': 'fold', 'c': 'check_or_call', 'r': 'complete_bet_or_raise_to'}


def parse_args():
    parser = ArgumentParser()

    parser.add_argument('name')
    parser.add_argument('game_path', type=Path)
    parser.add_argument('interp_path', type=Path)
    parser.add_argument('strategies_path', nargs='?', type=Path)

    return parser.parse_args()


class State:
    def __init__(self, game, h, deal):
        self.game = game
        self.h = h
        self.deal = deal

    def is_terminal(self):
        return not self.h.status or self.h.can_show_or_muck_hole_cards(False)

    def current_player(self):
        if self.h.actor_index is None:
            return -1
        else:
            return self.h.actor_index

    def chance_outcomes(self):
        if self.h.can_deal_hole():
            count = len(self.h.street.hole_dealing_statuses)
        else:
            count = self.h.street.board_dealing_count

        cards = []

        for card in map(repr, self.game.deck):
            if card not in ''.join(self.deal):
                cards.append(card)

        for combo in combinations(cards, count):
            yield ''.join(combo), 1 / comb(len(cards), count)

    def information_state_string(self):
        tokens = ['{}']
        actions = []

        for op in self.h.operations:
            if isinstance(op, BoardDealing):
                tokens.append('{}')
            elif isinstance(op, Folding):
                actions.append('f')
            elif isinstance(op, CheckingOrCalling):
                actions.append('c')
            elif isinstance(op, CompletionBettingOrRaisingTo):
                actions.append('r')

        tokens.append(''.join(actions))

        return ':'.join(tokens).format(
            self.deal[self.h.actor_index],
            *self.deal[2:],
        )

    def legal_actions(self):
        return [a for a, f in ACTIONS.items() if getattr(self.h, 'can_' + f)()]

    def child(self, a):
        h = deepcopy(self.h)

        if h.actor_index is not None:
            getattr(h, ACTIONS[a])()

            return State(self.game, h, self.deal)

        if h.can_burn_card():
            h.burn_card('??')

        if h.can_deal_hole():
            h.deal_hole('??' * len(h.street.hole_dealing_statuses))
        else:
            h.deal_board('??' * h.street.board_dealing_count)

        return State(self.game, h, [*self.deal, a])

    def returns(self):
        if not self.h.status:
            return list(self.h.payoffs)

        (hand_type,) = self.game.hand_types
        hands = []

        for hole in self.deal[:2]:
            hands.append(hand_type.from_game(hole, ''.join(self.deal[2:])))

        u = self.h.total_pot_amount / 2

        if hands[0] > hands[1]:
            return [u, -u]
        elif hands[0] < hands[1]:
            return [-u, u]
        else:
            return [0, 0]


def main():
    args = parse_args()
    game = getattr(pk, args.name)(AUTOMATIONS)
    A_js = load_A_js(2, args.game_path, args.interp_path)
    xs = load_strategies(2, args.strategies_path)
    writer = Writer(stdout)

    for history in Reader(stdin):
        writer.write(view(State(game, game(), []), history, A_js, xs))


if __name__ == '__main__':
    main()
