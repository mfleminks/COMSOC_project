import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations, count, product, repeat
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any
import networkx as nx
import matplotlib.pyplot as plt

import numpy as np
import numpy.typing as npt
import pandas as pd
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

        return ps.ordinal.mallows(1, len(self.alternatives), self.dispersion_coefficient, central_vote=self.central_votes[central_vote_idx])[0]


class BimodalMallows(MallowsGenerator):
    def __init__(self, voters: list, alternatives: list, dispersion_coefficient: float) -> None:
        super().__init__(
            voters,
            alternatives,
            dispersion_coefficient,
            central_votes=[alternatives, alternatives[::-1]],
        )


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
                 tolerance_distr=sp.stats.uniform,
                 pref_distr_kwargs={}
    ) -> None:
        self.num_voters = num_voters
        self.num_alternatives = num_alternatives

        self.alternatives = [f'a{i}' for i in range(num_alternatives)]

        self.pref_distr = pref_distr
        self.distance_metric = distance_metric

        self.preference_generator = pref_distr(self.voters, self.alternatives, **pref_distr_kwargs)
        self.set_preferences()

        self.calc_voter_distances()

        self.vote_probs = np.random.rand(self.num_voters)
        # This can go over the max distance, but in principle that's fine
        # self.tolerances = np.random.geometric(.2, num_voters)
        self.tolerances = tolerance_distr.rvs(size=num_voters)

        self.set_initial_delegations()

    def calc_voter_distances(self):
        self.distance_table = np.zeros((self.num_voters, self.num_voters))

        for v1 in self.voters:
            for v2  in self.voters:
                self.distance_table[v1, v2] = self.distance_metric(self.preferences[v1], self.preferences[v2])

    @property
    def voters(self):
        return range(self.num_voters)

    def set_preferences(self):
        self.preferences = [self.preference_generator.generate(voter) for voter in self.voters]

    # @lru_cache
    def voter_distance(self, v1, v2):
        # return self.distance_metric(self.preferences[v1], self.preferences[v2])
        # v1, v2 = sorted((v1, v2))
        # return self.distance_table[(v1, v2)]
        return self.distance_table[v1, v2]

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

    def do_better_response(self, max_iter: int | None = None, verbose=False, seed=None):
        """
        Use repeated best-response dynamics to find a pure Nash equilibrium.

        Parameters
        ----------
        max_iter : int, optional
            The maximum number of improving moves allowed before the algorithm terminates.
            If not specified, the algorithm runs until a pure NE or a repeating profile is found.
        verbose : bool, default False
            If set to `True`, progress information will be printed during the run.
        seed : int, optional
            If specified, this value will be used to seed `numpy.random`. This
            is only intended to make the shuffling deterministic, which is only
            an issue if this function is called from a worker process
        """
        if seed is not None:
            np.random.seed(seed)

        visited_profiles = defaultdict(int)

        for step in range(max_iter) if max_iter is not None else count():
            voters = list(self.voters)
            np.random.shuffle(voters)

            for voter in voters:
                expected_utils = [self.expected_util(voter, chain) if chain is not None else -np.inf
                                  for chain in self.possible_delegation_chains(voter)]

                best_response = np.argmax(expected_utils)

                if expected_utils[best_response] > expected_utils[self.delegations[voter]]:
                    if step == max_iter:
                        if verbose:
                            print("No Nash Equilibrium found within move limit")
                        return False
                    
                    self.delegations[voter] = best_response

                    profile = tuple(self.delegations)
                    if visited_profiles[profile] > 10:
                        raise ValueError("Loop detected in best-response dynamics")
                    visited_profiles[profile] += 1

                    # Improving move found -> restart outer loop
                    break
            else:
                # If no voter finds an improving move, end the better-response loop
                if verbose: print('Nash Equilibrium at step: ', step)
                return True

        return False

        # WIP: more exhaustive search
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

        if isinstance(self.preference_generator, EuclidianGenerator):
            nx.draw(alternative_graph, self.preference_generator.alternative_pos, node_color='red')

        plt.show()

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


def single_experiment(sim: RankingSimulation, max_moves: int, seed=42):
    nash, nash_drift, repeated, limit_reached, components = 0, 0, 0, 0, 0
    distances = []
    edges = []

    try:
        converged = sim.do_better_response(max_moves, verbose=False, seed=seed)
    except ValueError:
        # loop
        repeated += 1
        return nash, nash_drift, repeated, limit_reached, components, distances, edges

    if not converged: # no best response found within limit
        limit_reached += 1
        return nash, nash_drift, repeated, limit_reached, components, distances, edges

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

    return nash, nash_drift, repeated, limit_reached, components, distances, edges


SAMPLERS = {
    'euclid': EuclidianGenerator,
    'impartial': ICGenerator,
    'mallows': MallowsGenerator,
    'bimodal_mallows': BimodalMallows,
}


def run_experiments(
        voter_counts: list[int],
        alternative_counts: list[int],
        max_tolerance_fracs: list[float],
        num_instances: int,
        max_moves: int,
        seeds: list[int],
        output_dir="experimental_results/preferences",
        output_file="euclidian_correct_distance.csv",
        pref_sampler='euclid',
        mallows_phi=[.2]
):
    rows = []

    worker_seeds = count(1)

    for seed, voter_count, alternative_count, max_tolerance_frac, phi in product(seeds, voter_counts, alternative_counts, max_tolerance_fracs, mallows_phi):
        np.random.seed(seed)

        max_kt_dist = alternative_count * (alternative_count - 1) / 2
        max_tolerance = max_tolerance_frac * max_kt_dist
        if max_tolerance < 1:
            # Nothing interesting to be found here
            continue
        tolerance_distr = sp.stats.uniform(scale=max_tolerance)
        pref_distr_kwargs = {'dispersion_coefficient': phi} if 'mallows' in pref_sampler else {}

        nash, nash_drift, repeated, limit_reached, components = 0, 0, 0, 0, 0
        distances = []
        edges = []

        instances = [
            RankingSimulation(
                num_voters=voter_count,
                num_alternatives=alternative_count,
                pref_distr=SAMPLERS[pref_sampler],
                tolerance_distr=tolerance_distr,
                pref_distr_kwargs=pref_distr_kwargs,
            ) for _ in range(num_instances)
        ]

        with get_context("spawn").Pool() as pool:
            # res = pool.map(partial(single_experiment, max_moves=max_moves), instances)
            res = pool.starmap(single_experiment, zip(instances, repeat(max_moves), worker_seeds))

        for _nash, _nash_drift, _repeated, _limit_reached, _components, _distances, _edges in res:
            nash += _nash
            nash_drift += _nash_drift
            repeated += _repeated
            limit_reached += _limit_reached
            components += _components
            distances += _distances
            edges += _edges

        rows.append({
            "seed":                         seed,
            "sampler":                      pref_sampler,
            "phi":                          phi,
            "n":                            voter_count,
            "m":                            alternative_count,
            "max_moves":                    max_moves,
            "max_tolerance":                max_tolerance,
            "repeated_profiles":            repeated,
            "nash_count":                   nash,
            "nash_drift_count":             nash_drift,
            "avg_drift_per_nash":           len(distances) / nash       if nash else None,
            "avg_drift_distance_to_farthest":           np.mean(distances)          if distances else None,
            "avg_drift_edges_to_farthest":              np.mean(edges)              if edges else None,
            "limit_reached":                limit_reached,
            "avg_components":               components / nash           if nash else None,
            "avg_drifters_per_component":   len(distances) / components if components else None,
        })

        print(f"({seed = }) n={voter_count}, m={alternative_count}, {phi=}, tolerance=[0 -- {max_tolerance:.2f}]: {nash}/{num_instances} have NE, {nash_drift}/{nash} have drift")

    output = Path(output_dir) / output_file
    output.parent.mkdir(parents=True, exist_ok=True)

    # with output.open("w", newline="") as f:
    #     writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    #     writer.writeheader()
    #     writer.writerows(rows)

    df = pd.DataFrame(rows)
    df.to_csv(output, na_rep='NaN')

    print(f"Results written to {output}")

    return rows


def main():
    # sim = RankingSimulation(100, 10, EuclidianGenerator)

    # print(Counter(kt_distance(p1, p2) for p1, p2 in combinations(sim.preferences, r=2)))
    # print(sim.delegation_chains)

    # # sim.show_delegations()

    # sim.do_better_response(None, False)

    # for voter, chain in enumerate(sim.delegation_chains):
    #     print(f"voter {voter} has delegation chain {chain}; distance to chain end is {sim.voter_distance(voter, chain[-1])} (tol={sim.tolerances[voter]})")
    #     print(f"\t{sim.preferences[voter] = }")
    #     print(f"\t{sim.preferences[chain[-1]] = }")

    # cycles = sim.compute_cycles()
    # for cycle in cycles:
    #     print(cycle)

    # sim.show_delegations()

    parser = argparse.ArgumentParser()

    output_group = parser.add_argument_group('output')
    output_group.add_argument('--output-file', type=str, default='results.csv')
    output_group.add_argument('--output-dir', type=str, default='experimental_results/preferences')

    param_group = parser.add_argument_group('parameter space')
    param_group.add_argument('--voter-count', type=int, nargs='+', default=[25, 50, 50, 75, 100, 125])
    param_group.add_argument('--alternative-count', type=int, nargs='+', default=[2, 3, 4, 5, 10, 20])
    param_group.add_argument('--max-tolerance-frac', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75])
    param_group.add_argument('--pref-sampler', type=str, choices=['euclid', 'mallows', 'bimodal_mallows', 'impartial'], default='euclid')
    param_group.add_argument('--mallows-phi', type=float, nargs='+', default=[.2])

    experiment_group = parser.add_argument_group('experiments')
    experiment_group.add_argument('--num-instances', type=int, default=100)
    experiment_group.add_argument('--max_moves', type=int, default=10_000)
    experiment_group.add_argument('--seeds', type=int, nargs='+', default=[0],
                                  help="This is mainly a legacy param; it's simpler to increase num-instances instead of adding seeds")

    args = parser.parse_args()

    run_experiments(
        voter_counts=args.voter_count,
        alternative_counts=args.alternative_count,
        max_tolerance_fracs=args.max_tolerance_frac,
        num_instances=args.num_instances,
        max_moves=args.max_moves,
        seeds = args.seeds,
        output_dir=args.output_dir,
        output_file=args.output_file,
        # Prevent additional loops if multiple phi values are accidentally given for a different sampler
        mallows_phi=args.mallows_phi if 'mallows' in args.pref_sampler else [.2],
        pref_sampler=args.pref_sampler,
    )


if __name__ == '__main__':
    main()
