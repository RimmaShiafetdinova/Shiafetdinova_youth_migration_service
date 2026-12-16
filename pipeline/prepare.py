"""Шаг prepare: источник -> проверка -> метка класса -> train/test + manifest.

Вход:  configs/data.yaml, data/raw/cities.csv (если есть, иначе синтетика).
Выход: data/processed/{train,test}.csv и data/processed/manifest.json.
Повтор с теми же входами дает те же файлы и тот же data_version.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from sklearn.model_selection import train_test_split

from pipeline.common import PROCESSED, ROOT, load_yaml, replace_dir, write_json
from ymig.data import add_label, frame_sha256, load_source, validate_frame
from ymig.lineage import git_commit


def run(data_config: str | Path) -> dict:
    cfg = load_yaml(data_config)
    raw, source = load_source(ROOT / cfg["raw_path"], n=cfg["synthetic_n"], seed=cfg["seed"])
    n_raw = len(raw)
    df = add_label(validate_frame(raw))

    train, test = train_test_split(
        df, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=df["label"]
    )
    data_hash = frame_sha256(df)
    manifest = {
        "data_version": data_hash[:12],
        "data_sha256": data_hash,
        "train_sha256": frame_sha256(train),
        "test_sha256": frame_sha256(test),
        "source": source,
        "rows_raw": n_raw,
        "rows_dropped": n_raw - len(df),
        "rows_train": len(train),
        "rows_test": len(test),
        "label_counts": df["label"].value_counts().to_dict(),
        "seed": cfg["seed"],
        "test_size": cfg["test_size"],
        "prepared_by_commit": git_commit(),
    }

    old = PROCESSED / "manifest.json"
    if old.exists():
        from pipeline.common import read_json

        if read_json(old).get("data_sha256") == data_hash:
            print(f"prepare: данные не изменились (data_version={manifest['data_version']}), файлы не трогаю")
            return read_json(old)

    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=PROCESSED.parent, prefix=".prepare-"))
    try:
        train.to_csv(tmp / "train.csv", index=False)
        test.to_csv(tmp / "test.csv", index=False)
        write_json(tmp / "manifest.json", manifest)
        replace_dir(tmp, PROCESSED)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"prepare: data_version={manifest['data_version']} train={len(train)} test={len(test)} source={source['kind']}")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-config", default=str(ROOT / "configs" / "data.yaml"))
    run(p.parse_args().data_config)


if __name__ == "__main__":
    main()
