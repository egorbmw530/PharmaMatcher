"""Детерминированные unit/smoke проверки на синтетике, без загрузок и сети."""

import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from src.entity_matching.integrity import SEED, normalize_name, load_embedding_cache
from src.entity_matching.models import CharCNN, PharmaMatcher, listwise_loss
from src.entity_matching.retrieval import (
    build_candidates,
    fingerprint,
    retrieve_candidates,
    edit_similarity,
    FEATURE_NAMES,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_char_padding_empty_unknown_and_short(self):
        model = CharCNN(20).eval()
        short = torch.tensor([[2, 3, 4, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        with torch.no_grad():
            a = model(short)
            b = model(torch.nn.functional.pad(short, (0, 20)))
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(float(a[2].abs().sum()), 0.0)
        self.assertGreater(float(a[1].abs().sum()), 0.0)
        self.assertTrue(torch.allclose(model(torch.tensor([[1]])), a[1:2], atol=1e-6))

    def test_full_window_padding_does_not_win_pool(self):
        model = CharCNN(5).eval()
        # k=2 не имеет ни одного полного окна: вклад до proj строго нулевой.
        seen = []
        handle = model.proj[0].register_forward_pre_hook(
            lambda m, args: seen.append(args[0].detach())
        )
        model(torch.tensor([[2, 0, 0, 0, 0]]))
        handle.remove()
        self.assertEqual(float(seen[0][:, 48:].abs().sum()), 0.0)

    def test_forward_backward_none_mask_and_checkpoint_each_mode(self):
        for mode in ("char", "features", "full"):
            with self.subTest(mode=mode):
                model = PharmaMatcher(20, 8, len(FEATURE_NAMES), mode)
                q = torch.randint(1, 20, (2, 8))
                c = torch.randint(1, 20, (2, 3, 8))
                qd, cd = torch.randn(2, 8), torch.randn(2, 3, 8)
                x = torch.randn(2, 3, len(FEATURE_NAMES))
                valid = torch.tensor([[True, True, False], [False, False, False]])
                train_mask = valid.clone()
                train_mask[0, 1] = False  # related ID
                y = torch.tensor([0, 3])
                before = {k: v.clone() for k, v in model.state_dict().items()}
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                logits = model(q, c, qd, cd, x, valid)
                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertTrue(torch.isneginf(logits[1, :3]).all())
                loss = listwise_loss(logits, y, train_mask)
                optimizer.zero_grad()
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all())
                optimizer.step()
                self.assertTrue(
                    any(
                        not torch.equal(v, before[k])
                        for k, v in model.state_dict().items()
                    )
                )
                model.eval()
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "weights.pt"
                    torch.save(model.state_dict(), path)
                    restored = PharmaMatcher(20, 8, len(FEATURE_NAMES), mode).eval()
                    restored.load_state_dict(torch.load(path, weights_only=True))
                    with torch.no_grad():
                        expected = model(q, c, qd, cd, x, valid)
                        actual = restored(q, c, qd, cd, x, valid)
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertEqual(int(actual[1].argmax()), 3)
                # Related-ID маска влияет на loss, на inference её не передаём.
                self.assertTrue(torch.isfinite(actual[0, 1]))

    def test_masked_target_fails_loudly(self):
        with self.assertRaises(ValueError):
            listwise_loss(
                torch.zeros(1, 3), torch.tensor([0]), torch.tensor([[False, True]])
            )


class RetrievalTests(unittest.TestCase):
    def test_normalized_variants_hidden_and_molecules_distinct(self):
        names = np.array(
            ["AK-112", "ＡＫ 112", "different alias", "other", "otheralias"]
        )
        mol = np.array([0, 0, 0, 1, 1])
        cs, branches, _, _ = retrieve_candidates(
            "ak112", names, mol, np.ones(5), np.ones(5), 3
        )
        self.assertNotIn(0, cs)
        self.assertNotIn(1, cs)
        self.assertEqual(set(cs[cs >= 0]), {2, 3})
        self.assertEqual(len(set(mol[cs[cs >= 0]])), 2)
        self.assertEqual(int((cs < 0).sum()), 1)

    def test_union_of_independent_topk(self):
        names = np.array(["query", "aaa", "bbb", "ccc", "ddd"])
        mol = np.arange(5)
        cs, branches, _, _ = retrieve_candidates(
            "query",
            names,
            mol,
            np.array([10.0, 9, 8, 7, 6]),
            np.array([10.0, 6, 7, 8, 9]),
            2,
        )
        self.assertEqual(branches[0].tolist(), [1, 2])
        self.assertEqual(branches[1].tolist(), [4, 3])
        self.assertTrue(set(cs) <= set(branches[0]) | set(branches[1]))
        self.assertNotIn(0, cs)

    def test_no_eligible_candidate(self):
        cs, _, _, _ = retrieve_candidates(
            "AK112", np.array(["AK-112"]), np.array([0]), np.ones(1), np.ones(1), 2
        )
        self.assertEqual(cs.tolist(), [-1, -1])

    def test_normalizer_and_exact_distances(self):
        self.assertEqual(normalize_name(" ＡＫ—112  "), "ak112")
        self.assertEqual(normalize_name(" "), "")
        self.assertEqual(edit_similarity("", ""), 1.0)
        self.assertEqual(edit_similarity("a", "b"), 0.0)
        self.assertAlmostEqual(edit_similarity("abc", "ab"), 2 / 3)
        self.assertAlmostEqual(edit_similarity("ab", "ba", 2), 0.5)
        self.assertAlmostEqual(edit_similarity("kitten", "sitting"), 4 / 7)

    def test_cache_validation_invalidation_and_related_ids(self):
        d = pd.DataFrame(
            dict(
                name=["alpha", "alphabet", "beta", "betab", "gamma", "gammad"],
                mol=["a", "a", "b", "b", "c", "c"],
                group=["g1", "g1", "g1", "g1", "g2", "g2"],
                row=range(6),
            )
        )
        d["normalized"] = d.name.map(normalize_name)
        d.attrs["dense"] = np.eye(6, dtype=np.float32)
        d.attrs["sparse"] = sparse.eye(6, dtype=np.float32, format="csr")
        original = fingerprint(d, "train", 3, 6)
        d.attrs["sparse"].data[0] = 0.5
        self.assertNotEqual(original, fingerprint(d, "train", 3, 6))
        with tempfile.TemporaryDirectory() as tmp:
            a = build_candidates("train", d, tmp, 3, 6)
            b = build_candidates("train", d, tmp, 3, 6)
            for key in a:
                self.assertTrue(np.array_equal(a[key], b[key]))
            for i, q in enumerate(a["q"]):
                self.assertEqual(len(set(d.mol.iloc[a["c"][i]])), 3)
                if d.group.iloc[q] == "g1":
                    self.assertTrue(np.any(~a["mask"][i]))
            pointer = next(
                p
                for p in Path(tmp).glob("candidates_train_*.json")
                if "_chunk_" not in p.name and "_timing" not in p.name
            )
            meta = json.loads(pointer.read_text())
            npz = Path(tmp) / "blobs" / meta["blob"]
            npz.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                build_candidates("train", d, tmp, 3, 6)

    def test_bad_embedding_metadata_rejected_without_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "data/embeddings"
            folder.mkdir(parents=True)
            (folder / "unique_names.json").write_text('["alpha"]')
            (folder / "sapbert_checkpoint.json").write_text('{"revision":"wrong"}')
            with self.assertRaisesRegex(ValueError, "несовместимы"):
                load_embedding_cache(tmp, {})
            self.assertFalse((folder / "sapbert_embeddings.npy").exists())


if __name__ == "__main__":
    unittest.main()
