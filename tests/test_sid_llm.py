"""Part 6: semantic IDs shared by near-duplicates, resolution, mixes, decoding, pool recall."""

import numpy as np
import pandas as pd
import pytest

from evorec.data.market import MarketConfig, judge_grade, simulate_market
from evorec.sid_llm import (
    SIDGenerator,
    SIDGeneratorConfig,
    SIDIndex,
    Vocab,
    add_counter,
    discovery_flags,
    incremental_pool_recall,
    one_dcg,
    resnik_bits,
    resolve_top_quality,
    rq_kmeans,
    token_shares,
    uniqueness,
)


@pytest.fixture(scope="module")
def market():
    return simulate_market(MarketConfig(n_concepts=80, n_buyers=120, n_merchants=20, seed=1))


def test_market_has_near_duplicates_and_market_eligibility(market):
    p = market.products
    assert p.groupby("concept").size().max() > 1
    assert market.sold_in.any(1).all() and not market.sold_in.all()
    e = market.events
    assert np.all(np.diff(e["ts"]) >= 0)
    bought = e[e["action"] == 2]
    sold = market.sold_in[bought["product"], market.buyers["market"].to_numpy()[bought["buyer"]]]
    assert sold.all(), "buyers only buy what is sold in their market"


def test_near_duplicates_share_ids(market):
    codes = rq_kmeans(market.embeddings, 3, 8)
    same = market.products.groupby("concept").indices.values()
    share = np.mean([len({tuple(c) for c in codes[list(g)].tolist()}) == 1 for g in same])
    assert share > 0.9
    assert uniqueness(codes) < 1.0 and uniqueness(add_counter(codes)) == 1.0


def test_resnik_bits():
    codes = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
    # Items 0 and 1 share (0, 0), which covers 2 of 4 items: 1 bit. Items 0 and 3 share nothing.
    assert resnik_bits(codes, [[0, 1]]) == pytest.approx(1.0)
    assert resnik_bits(codes, [[0, 3]]) == pytest.approx(0.0)
    assert resnik_bits(codes, [[0, 1], [0, 3], [2]]) == pytest.approx(0.5)


def test_index_is_valid_only_where_a_product_is_sold():
    codes = np.array([[0, 0], [0, 1], [1, 0]])
    sold = np.array([[True, False], [False, True], [False, True]])
    index = SIDIndex(codes, sold)
    assert index.allowed((), 0).tolist() == [0]
    assert index.allowed((0,), 0).tolist() == [0]
    assert index.allowed((), 1).tolist() == [0, 1]
    assert index.eligible((0, 1), 0).tolist() == []


def test_search_resolution_picks_the_best_eligible_listing():
    codes = np.array([[0, 0], [0, 0], [0, 1]])
    index = SIDIndex(codes, np.array([[True], [True], [True]]))
    got = resolve_top_quality(codes[[0, 0, 2]], index, 0, np.array([0.2, 0.9, 0.5]), 3)
    assert got.tolist() == [1, 2]  # one product per ID, and no duplicates


def test_discovery_flags():
    events = pd.DataFrame({"buyer": [0, 0, 0, 0], "product": [0, 0, 1, 2], "action": [0, 2, 2, 2]})
    products = pd.DataFrame({"merchant": [0, 0, 1], "category": [0, 0, 0]})
    f = discovery_flags(events, products)
    assert f["new_product"].tolist() == [False, False, True, True]
    assert f["new_merchant"].tolist() == [False, False, False, True]
    assert not f["new_category"].any()


def test_a_click_in_the_same_session_does_not_hide_discovery():
    """Click then buy a new product in session 1; buy it again in session 2."""
    events = pd.DataFrame(
        {
            "buyer": [0, 0, 0, 0],
            "product": [0, 0, 0, 1],
            "action": [0, 2, 2, 2],
            "session": [1, 1, 2, 2],
        }
    )
    products = pd.DataFrame({"merchant": [0, 1], "category": [0, 1]})
    f = discovery_flags(events, products)
    assert f.loc[1].tolist() == [True, True, True]  # the same-session click is not history
    assert f.loc[2].tolist() == [False, False, False]  # a repeat purchase in a later session
    assert f.loc[3].tolist() == [True, True, True]


def test_simulated_purchases_include_discoveries(market):
    f = discovery_flags(market.events, market.products)
    assert f.sum().min() > 0, "every discovery stream needs examples"


def test_token_shares_follow_the_completion():
    s = token_shares(["search", "rec"], [40, 4], [3, 30])
    assert s.loc["search", "share of tokens"] == pytest.approx(43 / 77)
    assert s.loc["search", "share of loss"] == pytest.approx(3 / 33)


def test_incremental_pool_recall_counts_only_unique_finds():
    targets = [{1, 2}, {3}]
    cand = {"a": [[1], [3]], "b": [[1, 2], []]}
    t = incremental_pool_recall(cand, targets).set_index("generator")
    assert t.loc["a", "incremental pool recall (points)"] == pytest.approx(50.0)  # only a finds 3
    assert t.loc["b", "incremental pool recall (points)"] == pytest.approx(25.0)  # only b finds 2
    assert t["pool recall"].iloc[0] == pytest.approx(1.0)


def test_one_dcg_is_normalized_by_ten_perfect_products():
    """Grade 3 with every quality signal at zero gains 46.7 of 100 points."""
    assert one_dcg([3], [0.0], k=1) == pytest.approx(0.467, abs=0.0005)
    assert one_dcg([3] * 10, [1.0] * 10) == pytest.approx(1.0)


def test_judge_grades():
    m = simulate_market(MarketConfig(n_concepts=30, n_buyers=5, seed=2))
    p = m.products
    row = p.iloc[0]
    from evorec.data.market import ATTRIBUTES, TYPE_NAMES

    query = f"{ATTRIBUTES[row['attr1']]} {TYPE_NAMES[row['type']]}"
    assert judge_grade(m, query, [0]).tolist() == [3]
    other = p.index[p["category"] != row["category"]][0]
    assert judge_grade(m, query, [other]).tolist() == [0]


@pytest.mark.slow
def test_decoding_never_returns_an_invalid_id(market):
    codes = rq_kmeans(market.embeddings, 3, 8)
    vocab = Vocab(["a", "b"], 3, 8)
    prompts = [vocab.catalog("a" if i % 2 else "b") for i in range(len(codes))]
    gen = SIDGenerator(vocab, SIDGeneratorConfig(dim=16, epochs=2, batch=64)).fit(prompts, codes)
    index = SIDIndex(codes, market.sold_in)
    valid = [{tuple(c) for c in codes[market.sold_in[:, m]].tolist()} for m in range(3)]
    for m in range(3):
        for decode in (gen.decode_ar, gen.decode_mtp):
            sids, lp = decode(prompts[0], index, m, 10)
            assert len(sids) and all(tuple(s) in valid[m] for s in sids.tolist())
            assert np.all(np.diff(lp) <= 1e-9)
        # Re-scoring in one batched pass gives the same joint log-probability as AR decoding.
        sids, ar_lp = gen.decode_ar(prompts[0], index, m, 5)
        assert gen.rescore(prompts[0], sids) == pytest.approx(ar_lp, abs=1e-4)
