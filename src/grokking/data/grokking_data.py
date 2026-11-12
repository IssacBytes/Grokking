"""Data for the grokking topic: addition modulo P = 113 (Nanda et al. 2023).

Examples. Every pair (a, b) with 0 <= a, b < 113 is one example, 113 * 113 =
12,769 in all. The input is the token sequence (a, b, '='), where the digits
are their own token ids and '=' is token 113, so the vocabulary has 114
tokens. The label is (a + b) mod 113, one of 113 classes, read at the '='
position.

Split (topic card, bullet "Split"). One fixed permutation of all pairs is
drawn with the seed SPLIT_SEED, a module constant that no run seed changes.
The first 10 percent of the permutation are the validation pairs, the next
f percent (f = the training fraction) are the training pairs, and the rest
are the test pairs. The validation pairs are therefore the same at every
fraction, and every seed of every run uses the same split; a run seed changes
only the initialization of the model. Counts are rounded to the nearest
integer, so at f = 0.3 the sets hold 1,277 / 3,831 / 7,661 pairs.

Usage:
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = make_split(0.3)
x has shape (n, 3) and dtype long, y has shape (n,) and dtype long.
"""
import torch

P = 113              # the modulus and the number of classes
EQUALS = P           # token id of '='; the vocabulary has P + 1 = 114 tokens
SPLIT_SEED = 0       # seed of the one fixed permutation; not a run seed
VAL_FRACTION = 0.1   # share of all pairs held out for validation


def all_pairs():
    """Returns the inputs (P * P, 3) and labels (P * P,) of every pair, in
    the order a = 0..112 outer, b = 0..112 inner."""
    a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
    a, b = a.flatten(), b.flatten()
    x = torch.stack([a, b, torch.full_like(a, EQUALS)], dim=1)   # tokens a, b, '='
    y = (a + b) % P
    return x, y


def make_split(train_fraction):
    """Returns ((x_train, y_train), (x_val, y_val), (x_test, y_test)) for the
    training fraction train_fraction, following the Split rule above."""
    x, y = all_pairs()
    n = P * P
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED))
    n_val = int(round(VAL_FRACTION * n))
    n_train = int(round(train_fraction * n))
    if n_train < 1 or n_val + n_train >= n:
        raise ValueError("train_fraction leaves the training set or the test "
                         "set empty; use a value between 0.001 and 0.89")
    val = perm[:n_val]
    train = perm[n_val:n_val + n_train]
    test = perm[n_val + n_train:]
    return (x[train], y[train]), (x[val], y[val]), (x[test], y[test])