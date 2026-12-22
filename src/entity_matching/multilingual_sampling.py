"""Deterministic EN/JA balance with bounded contribution of each molecular group."""

import random


def balanced_group_epoch(records, epoch=0):
    groups = {"en": {}, "ja": {}}
    for i, row in enumerate(records):
        if row["split"] != "train" or row["language"] not in groups:
            raise ValueError("Sampler accepts EN/JA Train only")
        language, group = row["language"], row["group"]
        if group in groups[language]:
            raise ValueError("At most one query per group/language is allowed")
        groups[language][group] = i
    if not all(groups.values()):
        raise ValueError("Both languages are required")
    rng = random.Random(567 + epoch)
    common = sorted(set(groups["en"]) & set(groups["ja"]))
    unique = {
        lang: sorted(set(values) - set(common)) for lang, values in groups.items()
    }
    count = min(map(len, unique.values()))
    selected = []
    for lang in ("en", "ja"):
        selected.extend((groups[lang][group], 0.5) for group in common)
        selected.extend(
            (groups[lang][group], 1.0) for group in rng.sample(unique[lang], count)
        )
    rng.shuffle(selected)
    if not selected:
        raise ValueError("No balanced group sample available")
    return [i for i, _ in selected], [weight for _, weight in selected]
