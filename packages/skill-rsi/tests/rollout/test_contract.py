import copy
import unittest

from skill_rsi.rollout.contract import check_audit, training_trace


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.policy = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
        self.document = {"capture_level": "tokens", "rollout_type": "train", "trainable": True,
                         "validation": [], "sequences": [{"role": "agent", "node_ids": ["a"],
                             "input_ids": [1, 2, 3, 4], "loss_mask": [0, 0, 1, 0],
                             "logprobs": [0, 0, -0.5, 0], "prompt_len": 2, "trainable": True}],
                         "turns": [{"node_id": "a", "n_prompt": 2, "n_sampled": 2,
                                    "sampled_logprobs": [-0.5, -1.0]}]}
        self.entries = [{"prompt_token_ids": [1, 2], "completion_token_ids": [3, 4],
                         "per_token_logps": [-0.5, -1.0], "loss_mask": [0, 0, 1, 0],
                         "metadata": {"node_id": "a", "model": "model", "sampling_params": self.policy}}]

    def convert(self):
        return training_trace(self.document, self.entries, model="model", sampling=self.policy)

    def test_partial_mask_is_preserved_without_retokenization(self):
        turn = self.convert()["turns"][0]
        self.assertEqual(turn["loss_mask"], [0, 0, 1, 0])
        self.assertEqual(turn["completion_token_ids"], [3, 4])

    def test_shared_prefix_is_not_emitted_twice(self):
        self.document["sequences"].append(copy.deepcopy(self.document["sequences"][0]))
        self.assertEqual(len(self.convert()["turns"]), 1)
        self.entries.append(copy.deepcopy(self.entries[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.convert()

    def test_rejects_invalid_token_probability_and_masks(self):
        for key, value in (("completion_token_ids", [True, 4]), ("per_token_logps", [-1]),
                           ("per_token_logps", [float("nan"), -1]),
                           ("per_token_logps", [0.1, -1]), ("loss_mask", [1, 0, 1, 1]),
                           ("loss_mask", [0, 0, True, 1])):
            with self.subTest(key=key, value=value):
                old = self.entries[0][key]
                self.entries[0][key] = value
                with self.assertRaises(ValueError):
                    self.convert()
                self.entries[0][key] = old

    def test_rejects_missing_agent_call(self):
        self.document["sequences"][0]["node_ids"].append("missing")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.convert()

    def test_rejects_eval_capture_even_with_token_fields(self):
        self.document["rollout_type"] = "eval"
        with self.assertRaisesRegex(ValueError, "not trainable"):
            self.convert()

    def test_rejects_changed_sampling_policy(self):
        self.entries[0]["metadata"]["sampling_params"] = {**self.policy, "temperature": 0.5}
        with self.assertRaisesRegex(ValueError, "sampling policy"):
            self.convert()

    def test_independent_audit_catches_a_missing_call(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            check_audit(self.document, [])


if __name__ == "__main__":
    unittest.main()
