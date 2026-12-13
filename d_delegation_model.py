from collections import Counter, defaultdict
from itertools import combinations, count
from functools import lru_cache
import networkx as nx
import matplotlib.pyplot as plt
import csv
from pathlib import Path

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

        self.pos_generator = x_distr(self.voters)
        self.set_pos()

        self.vote_probs = np.random.rand(num_voters)
        # This can go over the max distance, but in principle that's fine
        self.tolerances = 0.25 * np.random.rand(num_voters) if tolerance_distr is None else np.array(tolerance_distr(num_voters))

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
        """
        All possible delegation chains
        - voter i first in chain
        - only delegations within tolerance
        """
        for delegate, chain in enumerate(self.delegation_chains):
            if delegate == voter:
                yield [voter]
            elif self.voter_distance(voter, delegate) <= self.tolerances[voter]:
                try:
                    yield [voter] + chain[:chain.index(voter)]
                except ValueError:
                    yield [voter] + chain
            else:
                yield None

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
        visited_profiles = defaultdict(int)

        for step in range(max_iter + 1) if max_iter is not None else count():
            voters = list(self.voters)
            np.random.shuffle(voters)
            for voter in voters:
                # expected_utils = [self.expected_util(voter, chain) for chain in self.possible_delegation_chains(voter)]

                # This version ignores potential delegates outside tolerance
                expected_utils = [self.expected_util(voter, chain) if chain is not None else -np.inf 
                                  for chain in self.possible_delegation_chains(voter)]

                best_response = np.argmax(expected_utils)

                if expected_utils[best_response] > expected_utils[self.delegations[voter]]:
                    if step == max_iter:
                        if verbose:
                            print("No Nash Equilibrium found within move limit")
                        return False

                    if verbose:
                        if step % 50 == 0:
                            # better move
                            print(f"Iteration {step}: Voter {voter} switched from {self.delegations[voter]}(u={expected_utils[self.delegations[voter]]:.5f}) to {best_response}(u={expected_utils[best_response]:.5f})")

                    self.delegations[voter] = best_response

                    profile = tuple(self.delegations)
                    if visited_profiles[profile] > 10:
                        raise ValueError("Loop detected in best-response dynamics")
                    visited_profiles[profile] += 1

                    # Improving mode found -> restart outer loop
                    break
            else:
                # If no voter finds an improving move, end the better-response loop
                if verbose: print('Nash Equilibrium at step: ', step)
                return True

        return False


    def preference_drift(self, voter):
        """
        Whenever there exists a chain whose farthest delegate is closer than the current chain's farthest delegate.
        - if both chains are already within tolerance, not considered drift
        """
        current_chain = self.delegation_chains[voter]
        current_max_distance = max(self.voter_distance(voter, delegate) for delegate in current_chain)

        for delegate, chain in enumerate(self.possible_delegation_chains(voter)):
            if chain is None or delegate == voter:
                continue

            alternative_max_distance = max(self.voter_distance(voter, delegate) for delegate in chain)
            # not drift if both chains are already within tolerance
            if (alternative_max_distance < current_max_distance 
                and current_max_distance > self.tolerances[voter]):
                return True

        return False


    def show_delegations(self):
        G = nx.DiGraph()
        fig, ax = plt.subplots()
        G.add_edges_from(enumerate(self.delegations))

        pos = {i: [self.x[i], np.random.rand() * 0.2] for i in self.voters}

        nx.draw(G, pos, cmap=plt.get_cmap('jet'))
        nx.draw_networkx_labels(G, pos)

        ax.set_aspect('equal')
        plt.show()

def run_experiments(voter_counts, tolerance_ranges, instances, max_moves, seed=0, output_dir="experimental_results/ideology"):
    np.random.seed(seed)
    rows = []

    for n in voter_counts:
        for low, high in tolerance_ranges:
            tolerance = np.random.uniform(low, high, n)
            nash, nash_drift, repeated, limit_reached, components = 0, 0, 0, 0, 0
            distances = []
            edges = []

            for _ in range(instances):
                sim = DefaultSimulation(n, XPosGenerator, tolerance_distr=lambda size: np.random.uniform(low, high, size))

                try:
                    converged = sim.do_better_response(max_moves, verbose=False)
                except ValueError:
                    # loop
                    repeated += 1

                converged = sim.do_better_response(max_moves, verbose=False)

                if not converged: # no best response found within limit
                    limit_reached += 1
                    continue

                nash += 1
                chains = sim.delegation_chains

                drift_voters = [voter for voter in sim.voters if sim.preference_drift(voter)]
                nash_drift += bool(drift_voters)

                for drift_voter in drift_voters:
                    chain_distances = [sim.voter_distance(drift_voter, delegate) for delegate in chains[drift_voter]]
                    distances.append(max(chain_distances)) # distance to farthest delegate
                    edges.append(int(np.argmax(chain_distances))) # number of edges from voter to farthest delegate

                graph = nx.DiGraph()
                graph.add_nodes_from(sim.voters)
                graph.add_edges_from(enumerate(sim.delegations))
                components += nx.number_weakly_connected_components(graph) # number of separated groups

            rows.append({
                "seed": seed,
                "n": n,
                "max_moves": max_moves,
                "tolerance_range": f"[{low} -- {high}]",
                "repeated_profile": f"{repeated}/{instances}",
                "nash_count": f"{nash}/{instances}",
                "nash_drift_count": f"{nash_drift}/{nash}"      if nash else None,
                "avg_drift_per_nash" : len(distances) / nash    if nash else None,
                "avg_drift_distance_to_farthest" : np.mean(distances)       if distances else None,
                "avg_drift_edges_to_farthest" : np.mean(edges)              if edges else None,
                "limit_reached" : f"{limit_reached}/{instances}",
                "avg_components": components / nash             if nash else None,
                "avg_drifters_per_component": len(distances) / components if components else None,
            })

            print(f"n={n}, tolerance=[{low} -- {high}]: {nash}/{instances} have NE, {nash_drift}/{nash} have drift")

    output = Path(output_dir) / "ideology_more_n_bigger_tol_ranges.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results written to {output}")

    return rows



def main():

    sim = DefaultSimulation(100, XPosGenerator)

    # print(Counter(kt_distance(p1, p2) for p1, p2 in combinations(sim.preferences, r=2)))
    #print(sim.delegation_chains)
    #sim.show_delegations()
    #sim.do_better_response(None, True)
    #sim.show_delegations()

    voter_counts = [25, 50, 75, 100, 125]
    #tolerance_ranges = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]
    tolerance_ranges = [(0, 0.1), (0, 0.2), (0, 0.3), (0, 0.5), (0, 0.6), (0, 0.7), (0, 0.75)]

    instances = 100 
    max_moves = 10000

    run_experiments(voter_counts, tolerance_ranges, instances, max_moves)


if __name__ == '__main__':
    main()
