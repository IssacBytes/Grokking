import torch

from grokking.data.grokking_data import make_split


def test_fixed_split_is_disjoint_complete_and_repeatable():
    first = make_split(0.3)
    second = make_split(0.3)
    assert [len(y) for _, y in first] == [3831, 1277, 7661]

    pairs = [set(map(tuple, x[:, :2].tolist())) for x, _ in first]
    assert all(a.isdisjoint(b) for i, a in enumerate(pairs) for b in pairs[i + 1 :])
    assert len(set.union(*pairs)) == 113 * 113
    assert all(torch.equal(x1, x2) and torch.equal(y1, y2)
               for (x1, y1), (x2, y2) in zip(first, second))
