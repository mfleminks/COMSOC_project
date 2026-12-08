from collections import Counter
from itertools import combinations
from functools import lru_cache
import networkx as nx
import matplotlib.pyplot as plt

import numpy as np
import scipy as sp


class PreferenceGenerator:
    def __init__(self, voters, alternatives) -> None:
        self.voters = voters
        self.alternatives = alternatives

    def generate(self, voter):
        raise NotImplementedError


class ICGenerator(PreferenceGenerator):
    def generate(self, voter):
        return [self.alternatives[i] for i in np.random.permutation(len(self.voters))]


class EuclidianGenerator(PreferenceGenerator):
    def __init__(self, voters, alternatives, ndims=2) -> None:
        super().__init__(voters, alternatives)

        self.ndims = ndims

        self.voter_pos = {v: np.random.random(self.ndims) for v in self.voters}

        self.alternative_pos = {a: np.random.random(self.ndims) for a in self.alternatives}

    def generate(self, voter):
        pos = self.voter_pos[voter]

        alt_dist = [(a, np.linalg.norm(pos - apos)) for a, apos in self.alternative_pos.items()]

        return [a for a, apos in sorted(alt_dist, key=lambda p: p[1])]


def kt_distance(pref1, pref2):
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

        self.vote_probs = np.array([.5 for voter in self.voters])
        # This can go over the max distance, but in principle that's fine
        self.tolerances = np.random.geometric(.25, num_voters)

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

    @property
    def delegation_chains(self):
        chains = []

        for voter in self.voters:
            chains.append([int(self.delegations[voter])])
            while (next_delegate := int(self.delegations[chains[-1][-1]])) not in chains[-1]:
                chains[-1].append(next_delegate)

        return chains

    def better_response(self):
        while True:
            for voter in self.voters:
                ...

    def show_delegations(self):
        G = nx.DiGraph()
        G.add_edges_from(enumerate(self.delegations))

        pos = nx.spring_layout(G)

        nx.draw(G, pos, cmap=plt.get_cmap('jet'))
        nx.draw_networkx_labels(G, pos)

        plt.show()


def main():
    sim = RankingSimulation(100, 5, EuclidianGenerator)

    # for p1, p2 in combinations(sim.preferences, r=2):
    #     print(kt_distance(p1, p2))
    print(Counter(kt_distance(p1, p2) for p1, p2 in combinations(sim.preferences, r=2)))
    print(sim.delegation_chains)

    sim.show_delegations()


if __name__ == '__main__':
    main()
