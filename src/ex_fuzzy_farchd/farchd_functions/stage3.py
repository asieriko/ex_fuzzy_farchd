#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb 19 13:51:00 2023

@author: asier
"""
from copy import deepcopy
import numpy as np
import ex_fuzzy.fuzzy_sets as fs
from src.ex_fuzzy_farchd.farchd_functions.Item import items_to_master_rule_base


def lateral_displacements(centers, genes):
    """
    Lateral tuning of one variable as in KEEL FARC-HD (2-tuple representation).

    Each label j has a gene g_j in [0, 1]; 0.5 means no change. The label is moved by
    (g_j - 0.5) times the distance between its center and the center of the neighbour
    label it moves towards (the right one for the first label, the left one for the last
    label). So each label can move at most half the way to its neighbour.

    :param centers: centers (peaks) of the labels of the variable, in increasing order.
    :param genes: tuning genes of the labels, in [0, 1].
    :return: array with the displacement of each label.
    """
    centers = np.asarray(centers, dtype=float)
    shift = np.asarray(genes, dtype=float) - 0.5
    gaps = np.diff(centers)
    if len(centers) == 1:
        return np.zeros(1)
    left_gap = np.concatenate([[gaps[0]], gaps])     # first label: uses the right gap
    right_gap = np.concatenate([gaps, [gaps[-1]]])   # last label: uses the left gap
    gap = np.where(shift < 0, left_gap, right_gap)
    gap[0], gap[-1] = gaps[0], gaps[-1]
    return shift * gap


def translate_ex_fuzzy_partitions(partitions: list, tunning_value_list: list[float]):
    """
    Returns a copy of the partitions with the lateral tuning applied.

    :param partitions: ex-fuzzy fuzzy variables.
    :param tunning_value_list: one gene in [0, 1] per label of each non-categorical
        variable, in order (see lateral_displacements).
    """
    partitionscopy = deepcopy(partitions)
    ix = 0
    for fuzzy_variable in partitionscopy:
        if type(fuzzy_variable[0]) == fs.categoricalFS or type(fuzzy_variable[0]) == fs.categoricalIVFS:
            continue

        nfs = len(fuzzy_variable.linguistic_variables)
        genes = tunning_value_list[ix:ix + nfs]
        ix += nfs
        if fuzzy_variable[0].type() == fs.FUZZY_SETS.t1:
            centers = [fset.membership_parameters[1] for fset in fuzzy_variable.linguistic_variables]
        else:
            centers = [fset.secondMF_upper[1] for fset in fuzzy_variable.linguistic_variables]
        displacements = lateral_displacements(centers, genes)
        for fuzzy_set, displacement in zip(fuzzy_variable.linguistic_variables, displacements):
            # FIXME: Deal with IVFS
            if fuzzy_set.type() == fs.FUZZY_SETS.t1:
                fuzzy_set.membership_parameters = (np.array(fuzzy_set.membership_parameters) + displacement).tolist()
            elif fuzzy_set.type() == fs.FUZZY_SETS.t2:
                fuzzy_set.secondMF_lower = (np.array(fuzzy_set.secondMF_lower) + displacement).tolist()
                fuzzy_set.secondMF_upper = (np.array(fuzzy_set.secondMF_upper) + displacement).tolist()

    return partitionscopy


def real_to_gray(number, bits=30):
    scaled = np.uint32((2**30-1) * (number + 0.5) + 0.5)
    gray = np.bitwise_xor(scaled >> 1, scaled)
    gray = np.binary_repr(gray, bits)
    gray = np.array([int(n) for n in gray])
    return gray

def reshape_chromosome(chromosome_flat, master_rule_base):
    lengths = [len(sublist) for sublist in master_rule_base]
    reshaped = []
    idx = 0
    for l in lengths:
        reshaped.append(chromosome_flat[idx:idx+l])
        idx += l
    return reshaped

def rule_base_from_chromosome(master_rule_base, chromosome, classes_dict, partitions):
    if sum(chromosome[0]) == 0:
        # FIXME: return empty rule base?
        return 0
    new_rule_base = items_to_master_rule_base(master_rule_base, classes_dict, partitions)
    rules_activations = reshape_chromosome(chromosome[0], new_rule_base)

    for rule_base, activations in zip(new_rule_base, rules_activations):
        for ix, (rule, active) in enumerate(zip(rule_base, activations)):
            if active == 0:
                rule_base.remove_rule(ix)

    translated_partitons = translate_ex_fuzzy_partitions(partitions, chromosome[1])
    new_rule_base.antecedents = translated_partitons

    return new_rule_base

def chromosome_evaluation_exfuzzy(chromosome, master_rule_base, partitions, classes_dict, x, y, delta, variant="paper", rule_penalty=True):
    """
    Fitness of a chromosome.

    paper (eq. 11): Fitness = #Hits / N - delta * NR_initial / (NR_initial - NR + 1),
        "penalized with the number of classes without selected rules and the number of
        uncovered patterns" (subtracted with weight 1; the paper gives no weight).
    keel (Individual.evaluate): Fitness = 100 * #Hits / N - w1 / (NR_initial - NR + 1)
        - 5 * #uncovered patterns - 5 * #classes without rules, with w1 = delta * NR_initial
        (w1 = 0 after the first restart: rule_penalty=False). Uncovered patterns are not hits.
    """
    N = len(y)
    NRinitial = len(master_rule_base)  # number of candidate rules
    NR = int(sum(chromosome[0]))  # number of selected rules
    y_idx = np.asarray(y.map(classes_dict))
    if NR == 0:
        n_classes = len(np.unique(y_idx))
        if variant == "paper":
            return  -delta * NRinitial / (NRinitial + 1.0) - N - n_classes
        w1 = delta * NRinitial if rule_penalty else 0.0
        return -w1 / (NRinitial + 1.0) - 5.0 * N - 5.0 * n_classes
    new_rule_base = rule_base_from_chromosome(master_rule_base, chromosome, classes_dict, partitions)

    y_out = np.asarray(new_rule_base.predict(x))
    hits = y_out == y_idx

    firing = np.asarray(new_rule_base.compute_firing_strengths(np.asarray(x)))
    covered = np.any(firing.reshape(N, -1) > 0, axis=1)
    n_uncovered = int(np.sum(~covered))
    selected_classes = {classes_dict[rule.class_j]
                        for rule, active in zip(master_rule_base, chromosome[0]) if active}
    n_classes_uncovered = len(set(np.unique(y_idx)) - selected_classes)
    if variant == "paper":
        return (np.sum(hits) / N - delta * NRinitial / (NRinitial - NR + 1.0)
                - n_classes_uncovered - n_uncovered)

    w1 = delta * NRinitial if rule_penalty else 0.0
    accuracy = 100.0 * np.sum(hits & covered) / N
    return accuracy - w1 / (NRinitial - NR + 1.0) - 5.0 * n_uncovered - 5.0 * n_classes_uncovered


def gray_distance(chromosome1, chromosome2, BITSGENE):
    c1, c2 = chromosome1[0], chromosome2[0]
    # Tuning genes are in [0, 1]; real_to_gray expects [-0.5, 0.5]
    c1i = np.array([real_to_gray(gene - 0.5) for gene in chromosome1[1]])
    c2i = np.array([real_to_gray(gene - 0.5) for gene in chromosome2[1]])
    return np.sum(c1 != c2) + np.sum(c1i != c2i)


def crossover(parent1, parent2, alpha=1):
    diff_cs = parent1[0] != parent2[0]
    diff_idxs = np.where(diff_cs)
    n_interchange = sum(diff_cs)//2
    selected_idx = np.random.choice(diff_idxs[0], size=n_interchange,
                                    replace=False)
    offspring1 = [parent1[0].copy(), parent1[1].copy()]
    offspring2 = [parent2[0].copy(), parent2[1].copy()]

    # HUX
    offspring1[0][selected_idx] = parent2[0][selected_idx]
    offspring2[0][selected_idx] = parent1[0][selected_idx]

    # PCBLX, as KEEL (Individual.xPC_BLX): each child is sampled around its own
    # parent, within alpha * |difference| and inside [0, 1]
    interval = alpha * np.abs(parent1[1] - parent2[1])
    offspring1[1] = np.random.uniform(np.maximum(parent1[1] - interval, 0.0),
                                      np.minimum(parent1[1] + interval, 1.0))
    offspring2[1] = np.random.uniform(np.maximum(parent2[1] - interval, 0.0),
                                      np.minimum(parent2[1] + interval, 1.0))

    return offspring1, offspring2


def start_population(rules, partitions, x, y, classes_dict, pop, delta, variant="paper", rule_penalty=True):
    CS = np.ones(len(rules))
    CT = np.full(sum([len(partition.linguistic_variables) for partition in partitions if type(partition[0]) != fs.categoricalFS]), 0.5)
    population = [[CS, CT]]
    fitnesses = [chromosome_evaluation_exfuzzy(population[-1], rules,
                                       partitions, classes_dict,x, y, delta, variant, rule_penalty)]
    for _ in range(pop-1):
        CSi = np.random.randint(2, size=len(rules))
        CTi = np.random.uniform(low=0.0, high=1.0, size=len(CT))
        population.append([CSi, CTi])
        fitnesses.append(chromosome_evaluation_exfuzzy(population[-1], rules,
                                               partitions, classes_dict,x, y, delta, variant, rule_penalty))
    return population, fitnesses


# Stage 3. Rule Selection and Lateral Tuning
VARIANTS = ("paper", "keel")


def stage3(rules, x, y, partitions, classes_dict, pop: int, evaluations: int, BITSGENE: int, delta: float, variant: str = "paper"):
    """
    CHC genetic algorithm for rule selection and lateral tuning.

    :param evaluations: maximum number of chromosome evaluations (KEEL default 15000).
    :param variant: "paper" (default) follows Alcala-Fdez et al. (2011); "keel" follows
        KEEL's implementation (Population.Generation) where it differs from the paper.    
    :return: the rule base of the best chromosome.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; use one of {VARIANTS}.")
    rule_penalty = True  # KEEL drops the penalty on the number of rules after a restart
    
    
    def evaluate(chromosome):
        return chromosome_evaluation_exfuzzy(chromosome, rules, partitions, classes_dict, x, y, delta, variant, rule_penalty)
 
    # 12. Generate the initial population with P chromosomes
    # 13. Evaluate the population

    population, fitnesses = start_population(rules, partitions,
                                             x, y, classes_dict, pop, delta, variant)
    n_evals = pop
    # 14. Initialize the threshold value taking into account Gray codings
    lenCT = len(population[0][1])
    Linitial = (lenCT * BITSGENE + len(rules)) / 4
    L = Linitial
    # 15. Generate the next population as following.
    while n_evals < evaluations:
        # 1) Shuffle the population and 2) select the parents two by two. Each
        # pair is crossed if the Hamming distance between the parent Gray
        # codings divided by 2 is more than L
        order = np.random.permutation(len(population))
        offspring, offspring_fitnesses = [], []
        for i in range(0, len(order) - 1, 2):
            dad, mom = population[order[i]], population[order[i + 1]]
            if gray_distance(dad, mom, BITSGENE) / 2 > L:
                children = crossover(dad, mom)
                if variant == "paper":
                    # The paper combines the two CS parts (HUX) with the two CT
                    # parts (PCBLX) into four offspring and keeps the best two
                    (cs1, ct1), (cs2, ct2) = children
                    children = [[cs1, ct1], [cs1, ct2.copy()], [cs2, ct1.copy()], [cs2, ct2]]
                # 3) Evaluate the new individuals
                children_fitnesses = [evaluate(child) for child in children]
                n_evals += len(children)
                if variant == "paper":
                    best_two = np.argsort(children_fitnesses, kind="stable")[::-1][:2]
                    children = [children[j] for j in best_two]
                    children_fitnesses = [children_fitnesses[j] for j in best_two]
                offspring.extend(children)
                offspring_fitnesses.extend(children_fitnesses)
        # 4) Join the parents with their offspring, and select the best P
        # individuals (parents first on ties, as KEEL's stable sort)
        joined = population + offspring
        joined_fitnesses = np.array(fitnesses + offspring_fitnesses)
        best = np.argsort(-joined_fitnesses, kind="stable")[:pop]
        has_new = bool(np.any(best >= len(population)))
        best_changed = bool(best[0] >= len(population))
        population = [joined[i] for i in best]
        fitnesses = list(joined_fitnesses[best])
        # 16. Paper: if the best chromosome does not change or there are no new
        # individuals in the population, L = L - Linitial * 0.1.
        # KEEL: if there are no new individuals, L = L - 1.
        if (variant == "paper" and not best_changed) or (variant == "keel" and not has_new):
            L -= Linitial * 0.1 if variant == "paper" else 1
            # 17. If L < 0, restart the population and initialize L. The best
            # chromosome is kept and the remaining are generated at random
            if L < 0:
                best_chromosome, best_fitness = population[0], fitnesses[0]
                if variant == "keel":
                    rule_penalty = False
                    best_fitness = evaluate(best_chromosome)
                population, fitnesses = start_population(rules, partitions,
                                                         x, y, classes_dict, pop, delta,
                                                         variant, rule_penalty)
                population[0], fitnesses[0] = best_chromosome, best_fitness
                n_evals += pop
                L = Linitial
        # 18. If the maximum number of evaluations isn't reached, go to Step 15
    final_rules = rule_base_from_chromosome(rules, population[0], classes_dict, partitions)
    return final_rules
