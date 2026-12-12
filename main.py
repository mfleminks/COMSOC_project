from collections import Counter
from itertools import combinations, count
from functools import lru_cache
import networkx as nx
import matplotlib.pyplot as plt

import numpy as np
import numpy.typing as npt
import scipy as sp
import prefsampling as ps


class PreferenceGenerator:
    def __init__(self, voters, alternatives) -> None:
        self.voters = voters
        self.alternatives = alternatives

    def generate(self, voter):
        raise NotImplementedError


class ICGenerator(PreferenceGenerator):
    """
    Preference generator based on impartial culture.
    """
    def generate(self, voter):
        return [self.alternatives[i] for i in np.random.permutation(len(self.alternatives))]


class EuclidianGenerator(PreferenceGenerator):
    """
    Preference generator based on Euclidian distance.
    """
    def __init__(self, voters, alternatives, ndims=2) -> None:
        super().__init__(voters, alternatives)

        self.ndims = ndims

        self.voter_pos = {v: np.random.random(self.ndims) for v in self.voters}

        self.alternative_pos = {a: np.random.random(self.ndims) for a in self.alternatives}

    def generate(self, voter):
        pos = self.voter_pos[voter]

        alt_dist = [(a, np.linalg.norm(pos - apos)) for a, apos in self.alternative_pos.items()]

        return [a for a, apos in sorted(alt_dist, key=lambda p: p[1])]


class MallowsGenerator(PreferenceGenerator):
    """
    Preference generator based on Mallow's model, with support for the multimodal version.

    Parameters
    ----------
    voters : list
        The list of voters
    alternatives : list
        The list of alternatives
    dispersion_coefficient : float
        The parameter `phi` in Mallow's model. The probability of a preference
        being selected is proportional to `phi**d`, where d is the KT distance
        between the preference and central vote. Must be between 0 and 1.
    central_votes : list[list[int]], optional
        A list of central votes for the multimodal model.
        If this is not provided, the generator defaults to the unimodal model with central vote `[0..len(alternatives) - 1]`
    central_vote_weights : list[float], optional
        The relative weights with which the central votes are selected as the basis for the model.
        If not specified, all central votes receive equal weights.
        The generator normalizes these into a probability distribution.
        This parameter is ignored if `central_votes` is not specified.
        A `ValueError` is raised if the lengths of both lists don't match.
    """
    def __init__(self,
                 voters,
                 alternatives,
                 dispersion_coefficient,
                 central_votes: list[list[int]] | None = None,
                 central_vote_weights: list[float] | None = None
    ) -> None:
        super().__init__(voters, alternatives)

        self.dispersion_coefficient = dispersion_coefficient

        self.central_votes = central_votes if central_votes is not None else [list(range(len(alternatives)))]
        _central_vote_weights = np.array(central_vote_weights) if central_vote_weights is not None else np.ones(len(self.central_votes))
        self.central_vote_probabilities = _central_vote_weights / _central_vote_weights.sum()

    def generate(self, voter):
        central_vote_idx = np.random.choice(len(self.central_votes), p=self.central_vote_probabilities)

        # return [self.alternatives[i] for i in self.preferences[voter]]
        return [self.alternatives[i] for i in ps.ordinal.mallows(1, len(self.alternatives), self.dispersion_coefficient, central_vote=self.central_votes[central_vote_idx])]


def kt_distance(pref1, pref2):
    """"
    Kendall-Tau distance, equivalent to swap distance (apparently).
    Calculated as the number of pairs that change relative ranking from one
    preference to the other.
    """
    ranks1 = {alt: r for r, alt in enumerate(pref1)}
    ranks2 = {alt: r for r, alt in enumerate(pref2)}

    res = 0
    for alt1, alt2 in combinations(pref1, r=2):
        if (ranks1[alt1] < ranks1[alt2]) != (ranks2[alt1] < ranks2[alt2]):
            res += 1

    return res


class RankingSimulation:
    def __init__(self,
                 num_voters: int,
                 num_alternatives: int,
                 pref_distr: type[PreferenceGenerator],
                 distance_metric=kt_distance,
                 tolerance_distr=None  # TODO function returning np.NDArray
    ) -> None:
        self.num_voters = num_voters
        self.num_alternatives = num_alternatives

        self.alternatives = [f'a{i}' for i in range(num_alternatives)]

        self.pref_distr = pref_distr
        self.distance_metric = distance_metric

        self.preference_generator = pref_distr(self.voters, self.alternatives)
        self.set_preferences()

        self.vote_probs = np.random.rand(self.num_voters)
        # This can go over the max distance, but in principle that's fine
        self.tolerances = np.random.geometric(.2, num_voters)

        self.set_initial_delegations()

    @property
    def voters(self):
        return range(self.num_voters)

    def set_preferences(self):
        self.preferences = [self.preference_generator.generate(voter) for voter in self.voters]

    @lru_cache
    def voter_distance(self, v1, v2):
        return self.distance_metric(self.preferences[v1], self.preferences[v2])

    def set_initial_delegations(self):
        dists = np.array([[self.voter_distance(v1, v2) for v2 in self.voters] for v1 in self.voters])
        util_if_delegate = self.tolerances[:, np.newaxis] - dists

        self.delegations = (self.vote_probs * util_if_delegate).argmax(axis=1)

    def _delegation_chains(self, delegations: list[int]):
        """
        chains[-1] : chain currently being built
        chains[-1][-1] : last delegate in the chain
        """
        chains = []

        for voter in self.voters:
            chains.append([voter])
            # extend chain until delegate is already in chain
            while (next_delegate := int(delegations[chains[-1][-1]])) not in chains[-1]:
                chains[-1].append(next_delegate)

        return chains

    @property
    def delegation_chains(self):
        return self._delegation_chains(self.delegations)

    def possible_delegation_chains(self, voter):
        for delegate, chain in enumerate(self.delegation_chains):
            if delegate == voter:
                yield [voter]
            else:
                try:
                    yield [voter] + chain[:chain.index(voter)]
                except ValueError:
                    yield [voter] + chain

    def expected_util(self, voter: int, chain: list[int]) -> float:
        """
        Expected utility of `voter` if `chain` were their delegation chain.
        If `voter` appears in the chain, the voter before them is taken as the endpoint.
        """
        tol = self.tolerances[voter]

        res = 0
        prob_to_reach = 1

        for delegate in chain:
            # if delegate == voter:
            #     break

            res += prob_to_reach * (self.vote_probs[delegate]) * (tol - self.voter_distance(voter, delegate))
            prob_to_reach *= (1 - self.vote_probs[delegate])

        return res

    def do_better_response(self, max_iter: int | None = None, verbose=False):
        visited_profiles = set()

        for step in range(max_iter) if max_iter is not None else count():
            voters = list(self.voters)
            np.random.shuffle(voters)

            for voter in voters:
                expected_utils = [self.expected_util(voter, chain) for chain in self.possible_delegation_chains(voter)]
                best_response = np.argmax(expected_utils)

                if expected_utils[best_response] > expected_utils[self.delegations[voter]]:
                    if verbose:
                        print(f"Iteration {step}: Voter {voter} switched from {self.delegations[voter]}(u={self.expected_util(voter, self.delegation_chains[voter])}) to {best_response}(u={self.expected_util(voter, self.delegation_chains[best_response])})")

                    self.delegations[voter] = best_response

                    if profile := tuple(self.delegations) in visited_profiles:
                        raise ValueError("Loop detected in best-response dynamics")
                    visited_profiles.add(tuple(self.delegations))

                    # Improving move found -> restart outer loop
                    break
            else:
                # If no voter finds an improving move, end the better-response loop
                break

        # visited_profiles = {}

        # queue = [self.delegations]
        # while True:
        #     delegations = queue.pop()
        #     improving_moves = []

        #     for voter in self.voters:
        #         chains = [delegate + chain if delegate != voter else chain for delegate, chain in enumerate(self._delegation_chains(delegations))]
        #         expected_utils = [self.expected_util(voter, chain) for chain in chains]

        #         current_util = expected_utils[voter]

        #         improving_moves.extend(np.nonzero(expected_utils > np.array(current_util)))

        #     queue.extend(improving_moves)


    def compute_cycles(self):
        cycles = set()
        chains = self.delegation_chains
        for chain in chains:
            # Check if end of a chain points to start
            # Exclude self delegations
            start, end = chain[0], chain[-1]
            if start != end and len(chains[end]) > 1:
                if chains[end][1] == start:
                    cycles.add(frozenset(chain))

        return cycles

    def show_delegations(self):
        alternative_graph = nx.Graph()
        alternative_graph.add_nodes_from(self.alternatives)

        delegation_graph = nx.DiGraph()
        delegation_graph.add_edges_from(enumerate(self.delegations))

        if isinstance(self.preference_generator, EuclidianGenerator):
            pos = self.preference_generator.voter_pos
        else:
            pos = nx.spring_layout(delegation_graph)

        nx.draw(delegation_graph, pos, cmap=plt.get_cmap('jet'))
        nx.draw_networkx_labels(delegation_graph, pos)

        nx.draw(alternative_graph, self.preference_generator.alternative_pos, node_color='red')

        plt.show()


def main():
    sim = RankingSimulation(100, 10, EuclidianGenerator)

    print(Counter(kt_distance(p1, p2) for p1, p2 in combinations(sim.preferences, r=2)))
    print(sim.delegation_chains)

    # sim.show_delegations()

    sim.do_better_response(None, False)

    for voter, chain in enumerate(sim.delegation_chains):
        print(f"voter {voter} has delegation chain {chain}; distance to chain end is {sim.voter_distance(voter, chain[-1])} (tol={sim.tolerances[voter]})")
        print(f"\t{sim.preferences[voter] = }")
        print(f"\t{sim.preferences[chain[-1]] = }")

    cycles = sim.compute_cycles()
    for cycle in cycles:
        print(cycle)

    sim.show_delegations()


    # num_equilibrium = 0
    # sample_size = 50
    # for sample in range(sample_size):
    #     try:
    #         RankingSimulation(100, 5, EuclidianGenerator).do_better_response(None, False)
    #         num_equilibrium += 1
    #     except ValueError:
    #         pass

    # print(f"{num_equilibrium} out of {sample_size} found an NE.")


if __name__ == '__main__':
    main()
