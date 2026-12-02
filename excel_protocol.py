"""Sample identities and experiment splits derived from the submission's Excel workbooks."""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
# The processed Train workbook concatenates source sheets in reverse sheet order.
DOMAINS = {
    "source": ((4, "LCO"), (3, "NCM"), (2, "LFP"), (1, "NFM")),
    "target": ((1, "LCO"), (2, "NFM"), (3, "NCA")),
}


def source_split(n_rows):
    """Return training, validation and test positions, retaining the training order."""
    fit, test = train_test_split(np.arange(n_rows), test_size=0.20, random_state=42)
    train, validation = train_test_split(fit, test_size=0.10, random_state=42)
    return train, validation, test


def workbook_index(role, root=None):
    """Identify rows in the Train/Test workbooks using raw sheet names and dimensions."""
    if role not in DOMAINS:
        raise ValueError("role must be 'source' or 'target'")
    folder = ROOT if root is None else Path(root)
    book = load_workbook(folder / "All-dataset.xlsx", read_only=True, data_only=True)
    frames = []
    try:
        for number, chemistry in DOMAINS[role]:
            sheet = f"{role.title()} #{number}"
            count = book[sheet].max_row - 1
            if count <= 0:
                raise ValueError(f"No curve rows found in {sheet}.")
            indices = np.arange(count)
            frames.append(pd.DataFrame({
                "sample_id": [f"{role.title()}_{number}_{i:05d}" for i in indices],
                "sheet": sheet, "domain": f"{chemistry} {role}", "role": role,
                "curve_id_in_sheet": indices,
            }))
    finally:
        book.close()
    index = pd.concat(frames, ignore_index=True)
    if role == "source":
        train, validation, test = source_split(len(index))
        for name, positions in (("source_train", train), ("source_validation", validation),
                                ("source_test", test)):
            index.loc[positions, "partition"] = name
    else:
        index["partition"] = "target_unlabeled_adaptation_and_posthoc_test"
    return index


def paper_manifest(root=None):
    """Rebuild the historical evaluation cohort; labels only restore its reporting order."""
    folder = ROOT if root is None else Path(root)
    index = workbook_index("target", folder)
    labels = pd.read_excel(folder / "Test-dataset_features.xlsx", usecols=["SOH"])["SOH"]
    if len(index) != len(labels) or not np.isfinite(labels).all():
        raise ValueError("The raw target sheets and the target feature workbook must align.")
    sorted_rows = index.assign(observed=labels).sort_values(["sheet", "observed"],
                                                            ascending=[True, False], kind="stable")
    # The original MoE evaluation converted Excel ranges (2..532, 533..1743,
    # 1744..3985) to iloc with (a - 1):b. Preserve its one-row boundary offset.
    ranges = ((1, 532), (532, 1743), (1743, 3985))
    if len(index) != 3984:
        raise ValueError("The manuscript cohort is defined for the original 3,984 target rows. "
                         "Use the inference script's --input option for a new test set.")
    rng = np.random.RandomState(42)
    selected = np.concatenate([rng.choice(np.arange(start, min(end, len(index))), 500,
                                          replace=False) for start, end in ranges])
    result = sorted_rows.iloc[selected][["sample_id", "domain"]].reset_index(drop=True)
    result.insert(0, "paper_row", np.arange(1, len(result) + 1))
    return result


def finetune_split(paper, source):
    """Rebuild the 15 labeled paper rows, 118 replay rows and shared validation split."""
    rng = np.random.RandomState(42)
    source_positions = rng.choice(len(source), int(round(0.01 * len(source))), replace=False)
    selected = np.concatenate([rng.choice(paper.loc[paper.domain == domain, "sample_id"],
                                          budget, replace=False)
                               for domain, budget in (("NFM target", 10), ("NCA target", 5))])
    replay = source.iloc[source_positions]
    ids = np.concatenate([selected, replay.sample_id.to_numpy()])
    split = pd.DataFrame({"sample_id": ids,
                          "pool": ["target"] * len(selected) + ["source replay"] * len(replay),
                          "split": "gradient training"})
    val = np.random.RandomState(42).permutation(len(ids))[:int(0.2 * len(ids))]
    split.loc[val, "split"] = "validation"
    return split, source_positions
