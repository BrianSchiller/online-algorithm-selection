"""Export the exact bin-packing streams of Rook et al.'s code (Jeroen's cache).

Their `cache_streams.pkl` (joblib) holds the 150 streams of their experiment:
sudden3, recurrent200 and smoothWFFF, stream seeds 0-49. Their instance
numbers are row positions in `BP_selected_features.csv` after sorting by
`best_algo`; this script maps them to our instance ids (`.bpp` file stems)
and writes one file per stream type:

    configs/rook_orders/<type>.csv.gz   columns: seed, instance_id, segment

in stream order. `segment` is 1 where the instance belongs to the drift
group (sudden3: NF; recurrent200: WF/NF), else 0, so drift points are the
positions where it changes. Their code is not imported: a stand-in module
lets joblib read the pickled objects.

    python scripts/export_rook_orders.py <their code dir> <E_120_N_40_60 dir>
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import joblib
import pandas as pd

DRIFT_GROUP = {"sudden3": {"NF"}, "recurrent200": {"WF", "NF"}, "smoothWFFF": set()}
OUT = Path(__file__).resolve().parent.parent / "configs" / "rook_orders"


class _Stub:
    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


class _AnyClass(types.ModuleType):
    def __getattr__(self, name: str) -> type:
        cls = type(name, (_Stub,), {})
        setattr(self, name, cls)
        return cls


def main(code_dir: str, bpp_dir: str) -> None:
    sys.modules["driftas"] = types.ModuleType("driftas")
    sys.modules["driftas.stream"] = _AnyClass("driftas.stream")
    streams = joblib.load(Path(code_dir) / "cache_streams.pkl")

    # their CSV is in file order: row r = r-th .bpp file (sorted by name)
    raw = pd.read_csv(Path(code_dir) / "Data" / "BP_selected_features.csv")
    stems = [f.stem for f in sorted(Path(bpp_dir).glob("*.bpp"))]
    if len(stems) != len(raw):
        raise ValueError(f"{len(stems)} .bpp files but {len(raw)} CSV rows.")
    if any(s[-6:-4] != b for s, b in zip(stems, raw["best_algo"], strict=True)):
        raise ValueError("CSV rows and .bpp files are not in the same order.")
    row_of = {tuple(r): i for i, r in enumerate(raw.itertuples(index=False))}
    if len(row_of) != len(raw):
        raise ValueError("Duplicate CSV rows: rows cannot be matched uniquely.")

    OUT.mkdir(parents=True, exist_ok=True)
    for kind, group in DRIFT_GROUP.items():
        frames = []
        for seed in range(50):
            gen = streams[(kind, str(seed))]
            table = gen.features[raw.columns]  # their sorted copy of the CSV
            rows = [row_of[tuple(table.loc[i])] for i in gen.instance_order]
            frames.append(
                pd.DataFrame(
                    {
                        "seed": seed,
                        "instance_id": [stems[r] for r in rows],
                        "segment": [int(raw.at[r, "best_algo"] in group) for r in rows],
                    }
                )
            )
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(OUT / f"{kind}.csv.gz", index=False)
        n = df.groupby("seed").size()
        rep = df.groupby("seed")["instance_id"].apply(lambda s: s.duplicated().sum())
        print(
            f"{kind}: {len(n)} seeds, {n.iloc[0]} instances each, "
            f"repeats per stream {rep.min()}-{rep.max()}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:3])
