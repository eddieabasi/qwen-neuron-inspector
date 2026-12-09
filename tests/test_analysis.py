"""Unit tests for the ranking and heatmap path. They do not download Qwen."""

from __future__ import annotations

import unittest

import torch

from app import (
    TABLE_COLUMNS,
    clamp_tokens,
    format_prediction,
    heatmap_matrix,
    is_mlp_hook_post,
    layer_activation,
    pretty_token,
    rank_neurons,
    render_heatmap,
    top_tokens_from_logits,
)


class HookFilterTests(unittest.TestCase):
    def test_keeps_post_and_gated_alias(self):
        self.assertTrue(is_mlp_hook_post("blocks.0.mlp.hook_post"))
        self.assertTrue(is_mlp_hook_post("blocks.23.mlp.out.hook_in"))

    def test_drops_neighbors(self):
        for name in (
            "blocks.0.mlp.hook_pre",
            "blocks.0.mlp.hook_out",
            "blocks.0.hook_mlp_out",
            "blocks.0.attn.hook_q",
            "blocks.0.ln2.hook_normalized",
            "hook_embed",
        ):
            self.assertFalse(is_mlp_hook_post(name), name)


class TokenTests(unittest.TestCase):
    def test_spaces_and_newlines_are_visible(self):
        self.assertEqual(pretty_token(" Paris"), "·Paris")
        self.assertEqual(pretty_token("a\nb"), "a\\nb")
        self.assertEqual(pretty_token(""), "∅")

    def test_long_tokens_are_clipped(self):
        clipped = pretty_token("abcdefghijklmnopqrstuvwxyz", limit=8)
        self.assertEqual(len(clipped), 8)
        self.assertTrue(clipped.endswith("…"))

    def test_clamp_is_a_no_op_under_the_limit(self):
        tokens = torch.arange(6).view(1, 6)
        clamped, truncated = clamp_tokens(tokens, limit=8)
        self.assertFalse(truncated)
        self.assertEqual(clamped.shape[-1], 6)

    def test_clamp_drops_the_tail(self):
        tokens = torch.arange(10).view(1, 10)
        clamped, truncated = clamp_tokens(tokens, limit=4)
        self.assertTrue(truncated)
        self.assertEqual(clamped.tolist(), [[0, 1, 2, 3]])


class RankingTests(unittest.TestCase):
    def test_peak_neuron_and_token(self):
        activation = torch.zeros(4, 6)
        activation[2, 5] = 3.5
        activation[1, 1] = 2.0
        activation[0, 1] = 0.5
        tokens = ["The", " capital", " of", " France"]
        table = rank_neurons([activation], tokens, top_k=2)
        self.assertEqual(list(table.columns), TABLE_COLUMNS)
        self.assertEqual(table.iloc[0]["Neuron"], 5)
        self.assertEqual(table.iloc[0]["Peak position"], 2)
        self.assertEqual(table.iloc[0]["Peak token"], "·of")
        self.assertEqual(table.iloc[0]["Peak activation"], 3.5)
        self.assertEqual(table.iloc[1]["Neuron"], 1)
        self.assertAlmostEqual(table.iloc[1]["Mean activation"], 2.5 / 4, places=4)

    def test_negative_coordinates_rank_below_quiet_ones(self):
        activation = torch.zeros(2, 3)
        activation[:, 0] = -4
        activation[1, 2] = 0.2
        table = rank_neurons([activation], ["a", "b"], top_k=3)
        self.assertEqual(table.iloc[0]["Neuron"], 2)
        self.assertEqual(table.iloc[-1]["Neuron"], 0)

    def test_top_k_larger_than_width_is_clamped(self):
        activation = torch.arange(6, dtype=torch.float32).view(2, 3)
        table = rank_neurons([activation], ["a", "b"], top_k=50)
        self.assertEqual(len(table), 3)

    def test_layer_activation_prefers_hook_post_and_drops_batch(self):
        cache = {
            "blocks.3.mlp.hook_post": torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
            "blocks.3.mlp.out.hook_in": torch.tensor([[[9.0, 9.0], [9.0, 9.0]]]),
        }
        got = layer_activation(cache, 3)
        self.assertEqual(got.shape, (2, 2))
        self.assertEqual(got[1, 1].item(), 4.0)

    def test_layer_activation_uses_the_alias_when_that_is_all_that_was_cached(self):
        cache = {"blocks.1.mlp.out.hook_in": torch.tensor([[0.5, 1.5]])}
        got = layer_activation(cache, 1)
        self.assertEqual(got.shape, (1, 2))
        self.assertEqual(got[0, 1].item(), 1.5)


class HeatmapAndPredictionTests(unittest.TestCase):
    def test_heatmap_rows_follow_peak_rank(self):
        activation = torch.zeros(3, 5)
        activation[0, 4] = 8
        activation[2, 1] = 3
        matrix, neurons = heatmap_matrix(activation, n_neurons=20)
        self.assertEqual(neurons[0], 4)
        self.assertEqual(neurons[1], 1)
        self.assertEqual(matrix.shape, (5, 3))
        image = render_heatmap(activation, ["The", " capital", " of"], layer=20, n_neurons=20)
        self.assertEqual(image.mode, "RGB")
        self.assertGreater(image.size[0], 100)
        self.assertGreater(image.size[1], 100)

    def test_prediction_table_uses_the_final_position(self):
        logits = torch.full((1, 2, 6), -20.0)
        logits[0, -1, 3] = 5
        logits[0, -1, 1] = 4
        rows = top_tokens_from_logits(logits, decode=lambda index: f"t{index}", k=2)
        self.assertEqual(rows[0][0], 3)
        self.assertGreater(rows[0][2], 0.5)
        text = format_prediction(rows)
        self.assertIn("t3", text)
        self.assertIn("Probability", text)


if __name__ == "__main__":
    unittest.main()
