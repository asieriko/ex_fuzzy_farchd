#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb 19 13:51:00 2023

@author: asier
"""
from copy import copy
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
    # Only the tuned parameters change: shallow copies of the variables and sets are
    # enough (and much faster than deepcopy, which dominated the cost of stage 3)
    partitionscopy = []
    ix = 0
    for fuzzy_variable in partitions:
        if type(fuzzy_variable[0]) == fs.categoricalFS or type(fuzzy_variable[0]) == fs.categoricalIVFS:
            partitionscopy.append(fuzzy_variable)
            continue

        nfs = len(fuzzy_variable.linguistic_variables)
        genes = tunning_value_list[ix:ix + nfs]
        ix += nfs
        if fuzzy_variable[0].type() == fs.FUZZY_SETS.t1:
            centers = [fset.membership_parameters[1] for fset in fuzzy_variable.linguistic_variables]
        else:
            centers = [fset.secondMF_upper[1] for fset in fuzzy_variable.linguistic_variables]
        displacements = lateral_displacements(centers, genes)
        tuned_sets = []
        for fuzzy_set, displacement in zip(fuzzy_variable.linguistic_variables, displacements):
            tuned_set = copy(fuzzy_set)
            # FIXME: Deal with IVFS
            if fuzzy_set.type() == fs.FUZZY_SETS.t1:
                tuned_set.membership_parameters = (np.array(fuzzy_set.membership_parameters) + displacement).tolist()
            elif fuzzy_set.type() == fs.FUZZY_SETS.t2:
                tuned_set.secondMF_lower = (np.array(fuzzy_set.secondMF_lower) + displacement).tolist()
                tuned_set.secondMF_upper = (np.array(fuzzy_set.secondMF_upper) + displacement).tolist()
            tuned_sets.append(tuned_set)
        tuned_variable = copy(fuzzy_variable)
        tuned_variable.linguistic_variables = tuned_sets
        partitionscopy.append(tuned_variable)

    return partitionscopy


def real_to_gray(number, bits=30):
    scaled = np.uint32((2**30-1) * (number + 0.5) + 0.5)
    gray = np.bitwise_xor(scaled >> 1, scaled)
    gray = np.binary_repr(gray, bits)
    gray = np.array([int(n) for n in gray])
    return gray


def _membership(fuzzy_set, values):
    membership = np.asarray(fuzzy_set.membership(values), dtype=float)
    if membership.ndim == 2:  # interval-valued (type-2): midpoint of the interval
        membership = membership.mean(axis=1)
    return membership


def _matching_from(items, n_samples, get_membership):
    cache = {}
    matching = np.ones((len(items), n_samples))
    for r, item in enumerate(items):
        for variable, label in zip(item.variables, item.labels):
            key = (int(variable), int(label))
            if key not in cache:
                cache[key] = get_membership(*key)
            matching[r] *= cache[key]
    return matching


def rule_matching(items, partitions, x):
    """
    Matching degree of each rule with each pattern: product t-norm of the memberships of
    its antecedents (paper, Section III-A). Shape (n_rules, n_samples).

    For type-2 partitions the membership interval is reduced to its midpoint (the paper
    only uses type-1 sets).
    """
    x = np.asarray(x, dtype=float)
    return _matching_from(items, x.shape[0],
                          lambda variable, label: _membership(partitions[variable][label], x[:, variable]))


class LateralTuning:
    """
    Applies the lateral tuning of a chromosome without building new fuzzy variables: the
    parameters of the trapezoidal/triangular sets are read once, and for each chromosome
    only the memberships that the selected rules need are computed. Gives the same values
    as translate_ex_fuzzy_partitions followed by rule_matching (other kinds of fuzzy sets
    use that slower path).
    """

    def __init__(self, partitions):
        self.partitions = partitions
        self.gene_slices, self.params = {}, {}
        self.fast = True
        ix = 0
        for variable, fuzzy_variable in enumerate(partitions):
            if type(fuzzy_variable[0]) == fs.categoricalFS or type(fuzzy_variable[0]) == fs.categoricalIVFS:
                continue
            n_labels = len(fuzzy_variable.linguistic_variables)
            self.gene_slices[variable] = slice(ix, ix + n_labels)
            ix += n_labels
            if all(type(fset) in (fs.FS, fs.triangularFS) for fset in fuzzy_variable.linguistic_variables):
                self.params[variable] = np.array([fset.membership_parameters
                                                  for fset in fuzzy_variable.linguistic_variables], dtype=float)
            else:
                self.fast = False

    def rule_matching(self, items, genes, x):
        """Same as rule_matching(items, translate_ex_fuzzy_partitions(partitions, genes), x)."""
        x = np.asarray(x, dtype=float)
        if not self.fast:
            return rule_matching(items, translate_ex_fuzzy_partitions(self.partitions, genes), x)
        displacements = {}

        def get_membership(variable, label):
            if variable not in self.gene_slices:  # categorical: not tuned
                return _membership(self.partitions[variable][label], x[:, variable])
            if variable not in displacements:
                displacements[variable] = lateral_displacements(self.params[variable][:, 1],
                                                                genes[self.gene_slices[variable]])
            params = (self.params[variable][label] + displacements[variable][label]).tolist()
            return np.asarray(fs.trapezoidal_membership(x[:, variable], params), dtype=float)

        return _matching_from(items, x.shape[0], get_membership)


def predict_from_matching(matching, items, classes_dict, n_classes, default_class, variant="paper"):
    """
    Fuzzy reasoning method of the weighted vote or additive combination (paper, eq. 2):
    each rule votes for its class with matching degree x rule weight (the confidence, eq. 1)
    and the class with the largest total vote wins.

    paper: patterns with a tie or that no rule matches get the default class (the class
        with most training patterns).
    keel: ties go to the first class; patterns that no rule matches get -1 (unclassified).
    """
    votes = np.zeros((n_classes, matching.shape[1]))
    if len(items):
        weights = np.array([item.confidence for item in items], dtype=float)
        classes = np.array([classes_dict[item.class_j] for item in items])
        np.add.at(votes, classes, matching * weights[:, None])
    best = votes.max(axis=0)
    prediction = votes.argmax(axis=0)
    if variant == "paper":
        tie = np.sum(votes == best, axis=0) > 1
        prediction[(best <= 0) | tie] = default_class
    else:
        prediction[best <= 0] = -1
    return prediction


class TunedRuleBase:
    """
    Rule base obtained by stage 3: the selected rules (Items) with the tuned partitions,
    using FARC-HD's inference (predict_from_matching).
    """

    def __init__(self, items, partitions, classes_dict, default_class, variant="paper"):
        self.items = list(items)
        self.partitions = partitions
        self.classes_dict = classes_dict
        self.default_class = default_class
        self.variant = variant

    def __len__(self):
        return len(self.items)

    def predict(self, x):
        """Class index of each pattern. Unclassified patterns (keel) get the default class."""
        matching = rule_matching(self.items, self.partitions, x)
        prediction = predict_from_matching(matching, self.items, self.classes_dict,
                                           len(self.classes_dict), self.default_class, self.variant)
        prediction[prediction < 0] = self.default_class
        return prediction

    def to_master_rule_base(self):
        """The rules as an ex-fuzzy MasterRuleBase (for printing or plotting)."""
        return items_to_master_rule_base(self.items, self.classes_dict, self.partitions)

    def print_rules(self, return_rules: bool = False):
        return self.to_master_rule_base().print_rules(return_rules)


def selected_items(rules, chromosome):
    return [rule for rule, active in zip(rules, chromosome[0]) if active]


def chromosome_evaluation_exfuzzy(chromosome, master_rule_base, partitions, classes_dict, x, y, delta, variant="paper", rule_penalty=True, tuning=None):
    """
    Fitness of a chromosome.

    paper (eq. 11): Fitness = #Hits / N - delta * NR_initial / (NR_initial - NR + 1),
        "penalized with the number of classes without selected rules and the number of
        uncovered patterns" (subtracted with weight 1; the paper gives no weight).
    keel (Individual.evaluate): Fitness = 100 * #Hits / N - w1 / (NR_initial - NR + 1)
        - 5 * #uncovered patterns - 5 * #classes without rules, with w1 = delta * NR_initial
        (w1 = 0 after the first restart: rule_penalty=False). Uncovered patterns are not hits.
    
    :param master_rule_base: list of candidate rules (Items).
    :param tuning: LateralTuning of the partitions (built here if None).
    """
    N = len(y)
    NRinitial = len(master_rule_base)  # number of candidate rules
    NR = int(sum(chromosome[0]))  # number of selected rules
    y_idx = np.asarray(y.map(classes_dict) if hasattr(y, "map") else y)
    n_classes = len(classes_dict)
    default_class = int(np.argmax(np.bincount(y_idx, minlength=n_classes)))

    items = selected_items(master_rule_base, chromosome)
    if tuning is None:
        tuning = LateralTuning(partitions)
    matching = tuning.rule_matching(items, chromosome[1], x)
    covered = np.any(matching > 0, axis=0)
    prediction = predict_from_matching(matching, items, classes_dict, n_classes, default_class, variant)
    hits = prediction == y_idx
    n_uncovered = int(np.sum(~covered))
    selected_classes = {classes_dict[item.class_j] for item in items}
    n_classes_uncovered = len(set(np.unique(y_idx)) - selected_classes)
    if variant == "paper":
        return (np.sum(hits) / N - delta * NRinitial / (NRinitial - NR + 1.0)
                - n_classes_uncovered - n_uncovered)

    w1 = delta * NRinitial if rule_penalty else 0.0
    accuracy = 100.0 * np.sum(hits) / N
    return accuracy - w1 / (NRinitial - NR + 1.0) - 5.0 * n_uncovered - 5.0 * n_classes_uncovered

def gray_codes(genes, BITSGENE=30):
    """Gray codes (as integers) of tuning genes in [0, 1], with BITSGENE bits each."""
    scaled = ((2**BITSGENE - 1) * np.asarray(genes, dtype=float) + 0.5).astype(np.uint64)
    return scaled ^ (scaled >> np.uint64(1))


def gray_distance(chromosome1, chromosome2, BITSGENE):
    """Hamming distance between two chromosomes: CS bits plus the Gray codes of the CT genes."""
    c1, c2 = chromosome1[0], chromosome2[0]
    different_bits = gray_codes(chromosome1[1], BITSGENE) ^ gray_codes(chromosome2[1], BITSGENE)
    return int(np.sum(c1 != c2) + np.sum(np.bitwise_count(different_bits)))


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


def start_population(rules, partitions, x, y, classes_dict, pop, delta, variant="paper", rule_penalty=True, tuning=None):
    CS = np.ones(len(rules))
    CT = np.full(sum([len(partition.linguistic_variables) for partition in partitions if type(partition[0]) != fs.categoricalFS]), 0.5)
    population = [[CS, CT]]
    fitnesses = [chromosome_evaluation_exfuzzy(population[-1], rules,
                                       partitions, classes_dict,x, y, delta, variant, rule_penalty, tuning)]
    for _ in range(pop-1):
        CSi = np.random.randint(2, size=len(rules))
        CTi = np.random.uniform(low=0.0, high=1.0, size=len(CT))
        population.append([CSi, CTi])
        fitnesses.append(chromosome_evaluation_exfuzzy(population[-1], rules,
                                               partitions, classes_dict,x, y, delta, variant, rule_penalty, tuning))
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
    tuning = LateralTuning(partitions)
    # class indices computed once (y.map in every evaluation was a noticeable cost)
    y = np.asarray(y.map(classes_dict) if hasattr(y, "map") else y)
    
    
    def evaluate(chromosome):
        return chromosome_evaluation_exfuzzy(chromosome, rules, partitions, classes_dict, x, y, delta, variant, rule_penalty, tuning)
 
    # 12. Generate the initial population with P chromosomes
    # 13. Evaluate the population

    population, fitnesses = start_population(rules, partitions,
                                             x, y, classes_dict, pop, delta, variant, tuning=tuning)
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
                                                         variant, rule_penalty, tuning)
                population[0], fitnesses[0] = best_chromosome, best_fitness
                n_evals += pop
                L = Linitial
        # 18. If the maximum number of evaluations isn't reached, go to Step 15
    y_idx = np.asarray(y.map(classes_dict) if hasattr(y, "map") else y)
    default_class = int(np.argmax(np.bincount(y_idx, minlength=len(classes_dict))))
    best = population[0]
    return TunedRuleBase(selected_items(rules, best), translate_ex_fuzzy_partitions(partitions, best[1]),
                         classes_dict, default_class, variant)
