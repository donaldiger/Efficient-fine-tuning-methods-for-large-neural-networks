"""
Map the 1000 ImageNet classes to the 10 CIFAR-10 classes with WordNet: an ImageNet class belongs to a CIFAR-10
class if one of its WordNet ancestors is in TARGETS. ImageNet has no deer class, so "deer" stays empty.
Minivan is both a car and a van (= truck) in WordNet; it goes to automobile, as in CIFAR-10.

Run from the repo root: python CNN/class_map.py      Prints the map, saves CNN/results/class_map.json
"""
import json
from collections import OrderedDict

import nltk

from config import RESULTS

TARGETS = {"airplane": ["airliner.n.01", "warplane.n.01"], "automobile": ["car.n.01"], "bird": ["bird.n.01"],
           "cat": ["domestic_cat.n.01"], "deer": ["deer.n.01"], "dog": ["dog.n.01"], "frog": ["frog.n.01"],
           "horse": ["equine.n.01"], "ship": ["ship.n.01"], "truck": ["truck.n.01"]}


def imagenet_wnids():
    """wnid -> class name for the 1000 classes in label order, from the Hugging Face dataset repo."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("ILSVRC/imagenet-1k", "classes.py", repo_type="dataset")
    scope = {"OrderedDict": OrderedDict}
    exec(open(path).read(), scope)                     # defines IMAGENET2012_CLASSES
    return scope["IMAGENET2012_CLASSES"]


def cifar_group(wnid):
    """CIFAR-10 class of an ImageNet wnid (e.g. 'n02099601'), or None."""
    from nltk.corpus import wordnet as wn
    syn = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
    ancestors = {syn} | set(syn.closure(lambda s: s.hypernyms() + s.instance_hypernyms()))
    hits = {c for c, names in TARGETS.items() for n in names if wn.synset(n) in ancestors}
    if hits == {"automobile", "truck"}:
        return "automobile"
    assert len(hits) <= 1, (wnid, hits)
    return hits.pop() if hits else None


if __name__ == "__main__":
    nltk.download("wordnet", quiet=True)
    names = [n.split(",")[0] for n in imagenet_wnids().values()]
    groups = {c: [] for c in TARGETS}
    for label, wnid in enumerate(imagenet_wnids()):
        c = cifar_group(wnid)
        if c:
            groups[c].append(label)
    with_cp = sorted(l for ls in groups.values() for l in ls)
    for c, ls in groups.items():
        print(f"{c} ({len(ls)}): {', '.join(names[l] for l in ls) or '-'}")
    print(f"with a CIFAR-10 counterpart: {len(with_cp)} classes, without: {1000 - len(with_cp)}")
    json.dump({"groups": groups, "with_counterpart": with_cp,
               "without_counterpart": sorted(set(range(1000)) - set(with_cp))},
              open(f"{RESULTS}/class_map.json", "w"), indent=1)
