import gzip

from synapses.descending import SCHEMA, pairs, rank, routes, selected
from synapses.descending_check import shared


def test_common_requires_the_same_relay_root_and_strong_last_edge():
    edges = {("a","x"):12, ("b","x"):6, ("c","x"):4, ("c","y"):12,
             ("x","d"):9, ("y","d"):9, ("x","e"):1}
    def scan():
        return shared(edges, ["a","b","c"], {"x","y"}, {"d","e"})
    assert scan() == {}
    edges["c","x"] = 5
    assert scan() == {("x","d"):(12,6,5,9)}


def test_pair_counts_and_total_input(tmp_path):
    table = tmp_path / "edges.gz"
    with gzip.open(table, "wb") as f:
        f.write(SCHEMA + b"\n1,2,A,3,ACH\n1,2,B,2,ACH\n4,2,A,15,GABA\n2,3,B,4,ACH\n")
    links, incoming = pairs(table, {"1"}, {"3"}, True)
    assert links == {("1","2"):5, ("2","3"):4}
    assert incoming == {"2":20, "3":4}
    assert rank(("1","2","3"), (5,4), incoming)[:2] == (-4,-.25)


def test_paths_stop_at_first_dn_and_require_strong_long_edges():
    edges = {("m","d"):1, ("m","r"):20, ("r","d"):4, ("r","r"):9,
             ("m","s"):10, ("s","d"):8, ("r","s"):5, ("s","r"):30,
             ("d","e"):100, ("m","other"):7, ("other","e"):9,
             ("m","optic"):200, ("optic","d"):80, ("r","other"):10}
    result = dict(routes(["m","other"], {"m","other","r","s"}, {"d","e"}, edges))
    assert result == {("m","d"):(1,), ("other","e"):(9,), ("m","r","d"):(20,4),
                      ("m","s","d"):(10,8), ("m","r","s","d"):(20,5,8)}
    assert selected("DNg12_c") and not selected("DNg120")


def test_rank_uses_weakest_edge_before_normalized_share():
    total = {"a":1000, "b":20, "d":500}
    assert rank(("m","a","d"), (10,10), total) < rank(("m","b","d"), (9,90), total)
    assert rank(("m","a","d"), (10,10), total) > rank(("m","b","d"), (10,10), total)
