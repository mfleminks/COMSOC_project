from collections import Counter
from itertools import combinations
from functools import lru_cache
import networkx as nx
import matplotlib.pyplot as plt

import numpy as np
import scipy as sp


def distance(xi, xj):
    return abs(xi - xj)


class PreferenceGenerator:
    def __init__(self, voters, alternatives) -> None:
        self.voters = voters
        self.alternatives = alternatives

    def generate(self, voter):
        raise NotImplementedError


class XPosGenerator(PreferenceGenerator):
    def __init__(self, voters):
        super().__init__(voters, 0)

    def generate(self, voter):
        return np.random.rand()


class DefaultSimulation:
    def __init__(self,
                 num_voters: int,
                 x_distr: type[PreferenceGenerator],
                 distance_metric=distance,
                 tolerance_distr=None  # TODO function returning np.NDArray
    ) -> None:
        self.num_voters = num_voters

        self.x_distr = x_distr
        self.distance_metric = distance_metric

        print(type(x_distr))
        self.pos_generator = x_distr(self.voters)
        self.set_pos()

        self.vote_probs = np.array([.5 for voter in self.voters])
        # This can go over the max distance, but in principle that's fine
        self.tolerances = np.random.geometric(.25, num_voters)

        self.set_initial_delegations()

    @property
    def voters(self):
        return range(self.num_voters)

    def set_pos(self):
        self.x = [self.pos_generator.generate(voter) for voter in self.voters]

    @lru_cache
    def voter_distance(self, v1, v2):
        return self.distance_metric(self.x[v1], self.x[v2])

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
    sim = DefaultSimulation(100, XPosGenerator)

    # for p1, p2 in combinations(sim.preferences, r=2):
    #     print(kt_distance(p1, p2))
    # print(Counter(distance(p1, p2) for p1, p2 in combinations(sim.x, r=2)))
    print(sim.delegation_chains)

    sim.show_delegations()


if __name__ == '__main__':
    main()
