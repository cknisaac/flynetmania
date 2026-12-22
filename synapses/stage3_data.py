"""Resumable public VFB MANC v1.2.3 export. Run with python -m synapses.stage3_data."""
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import requests

ROOT = Path("runs/stage3-manc")
CENSUS = Path("runs/manc-v12-cache/manc_v12_3_neurons.json.gz")
URL = "https://pdb.virtualflybrain.org/db/neo4j/tx/commit"
MATCH = "MATCH (a:Individual)-[:has_source]->(:DataSet {short_form:'Takemura2023a'}) "


def census():
    with gzip.open(CENSUS) as f:
        nodes = json.load(f)
    if len(nodes) != 23665 or len({n["sf"] for n in nodes}) != len(nodes):
        raise ValueError("Unexpected MANC census")
    return nodes


def query(session, statement, **params):
    for attempt in range(5):
        try:
            response = session.post(URL, timeout=180, json={"statements": [
                {"statement": statement, "parameters": params}]})
            response.raise_for_status()
            result = response.json()
            if result["errors"]:
                raise ValueError(result["errors"])
            return [item["row"] for item in result["results"][0]["data"]]
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    ids = [n["sf"] for n in census()]
    index = {key: i for i, key in enumerate(ids)}
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    session = requests.Session()
    remote = query(session, MATCH + "RETURN a.short_form")
    if sorted(row[0] for row in remote) != sorted(ids):
        raise ValueError("Remote census changed")
    parts = []
    for start in range(0, len(ids), 400):
        path = ROOT / f"{digest[:16]}-{start}.npy"
        if not path.exists():
            rows = query(session, """
                UNWIND $ids AS id
                MATCH (a:Individual {short_form:id})
                OPTIONAL MATCH (a)-[r:synapsed_to]->(b:Individual)
                RETURN id, collect([b.short_form,r.weight[0]])
            """, ids=ids[start:start+400])
            if sorted(r[0] for r in rows) != sorted(ids[start:start+400]):
                raise ValueError("Incomplete batch")
            batch = np.array([(index[a], index[b], int(w)) for a, edges in rows
                              for b, w in edges if b is not None], dtype=np.int64).reshape(-1, 3)
            with path.with_suffix(".tmp").open("wb") as f:
                np.save(f, batch)
            path.with_suffix(".tmp").replace(path)
        parts.append(np.load(path))
        print(start, len(parts[-1]), flush=True)
    edges = np.concatenate(parts)
    totals = query(session, MATCH + """
        MATCH (a)-[r:synapsed_to]->(b:Individual)
        RETURN count(r), sum(toInteger(r.weight[0]))""")[0]
    if totals != [len(edges), int(edges[:, 2].sum())] or np.any(edges[:, 2] <= 0):
        raise ValueError((totals, len(edges), edges[:, 2].sum()))
    print(totals, len(np.unique(edges[:, :2])), hashlib.sha256(edges.tobytes()).hexdigest())
    np.savez(ROOT / "graph.npz", edges=edges, ids=ids, totals=totals)


if __name__ == "__main__":
    export()
