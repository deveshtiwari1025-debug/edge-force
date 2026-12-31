"""Tests for EdgeForge recommender (`edgeforge recommend`).

The recommender ranks only *fitting* catalog models:
  1. "Runs well" (full GPU / unified memory) before "Runs with offload,
     slower" (partial GPU / CPU only).
  2. Within a verdict: largest model (parameters), then highest-quality
     quantization (bits per weight).
  3. "Runs with offload, slower": partial GPU before CPU only.
Only quantizations listed in the catalog are considered; "Won't fit" models
are never recommended.

Expected winners are hand-derived from the B1 fit matrix:
  * cpu-only-8gb: no GPU; all 5 fit in 7.2 GB usable RAM (largest total is
    Llama 5.19 GB, Phi-3 4.13 GB) -> largest = Phi-3 3.82B, CPU only.
  * laptop-16gb-4gb-vram: models that "Run well" fully in 3.60 GB usable
    VRAM: TinyLlama 1.1B, Qwen 0.49B, Gemma 2.61B. Largest = Gemma 2B.
    (Llama 1.24B is partial 12/16; Phi-3 3.82B is partial 31/32 -> slower.)
  * laptop-16gb-8gb-vram / desktop-32gb-24gb / workstation-64gb-48gb:
    all 5 "Run well"; largest = Phi-3 3.82B.
  * apple-m-16gb-unified: all fit in 14.4 GB shared memory; largest =
    Phi-3 3.82B, unified GPU.

Run with:  .venv/Scripts/python.exe -m pytest tests/test_recommend.py -v
"""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

import pytest

from catalog.fit_estimator import load_catalog
from catalog.recommend import (
    format_recommendation,
    rank_candidates,
    recommend,
)
from cli.edgeforge import main as edgeforge_main
from cli.hardware_detect import detect_hardware

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROFILE_NAMES = [
    "cpu-only-8gb",
    "laptop-16gb-4gb-vram",
    "laptop-16gb-8gb-vram",
    "desktop-32gb-24gb-vram",
    "apple-m-16gb-unified",
    "workstation-64gb-48gb-vram",
]

# (model_id, quantization, verdict, mode) hand-derived for each profile.
EXPECTED = {
    "cpu-only-8gb": (
        "phi-3-mini-4k-instruct", "Q4_K_M",
        "Runs with offload, slower", "cpu_only",
    ),
    "laptop-16gb-4gb-vram": (
        "gemma-2-2b-it", "Q4_K_M", "Runs well", "full_gpu",
    ),
    "laptop-16gb-8gb-vram": (
        "phi-3-mini-4k-instruct", "Q4_K_M", "Runs well", "full_gpu",
    ),
    "desktop-32gb-24gb-vram": (
        "phi-3-mini-4k-instruct", "Q4_K_M", "Runs well", "full_gpu",
    ),
    "apple-m-16gb-unified": (
        "phi-3-mini-4k-instruct", "Q4_K_M", "Runs well", "unified",
    ),
    "workstation-64gb-48gb-vram": (
        "phi-3-mini-4k-instruct", "Q4_K_M", "Runs well", "full_gpu",
    ),
}

ALL_MODEL_IDS = [
    "tinyllama-1.1b-chat",
    "qwen2.5-0.5b-instruct",
    "llama-3.2-1b-instruct",
    "gemma-2-2b-it",
    "phi-3-mini-4k-instruct",
]


def hardware(profile_name: str) -> dict:
    return detect_hardware(profile=profile_name).to_dict()


# --------------------------------------------------------------------------- #
# All 6 profiles: recommendation matrix
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_recommendation_matrix(profile_name):
    result = recommend(hardware(profile_name))
    rec = result["recommended"]
    assert rec is not None
    expected_id, expected_quant, expected_verdict, expected_mode = (
        EXPECTED[profile_name])
    assert rec["model_id"] == expected_id
    assert rec["quantization"] == expected_quant
    assert rec["verdict"] == expected_verdict
    assert rec["mode"] == expected_mode
    # The full estimator result is embedded, still labeled as an estimate.
    assert rec["estimate"]["estimate"] is True
    assert rec["estimate"]["verdict"] == expected_verdict


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_why_is_printed_and_mentions_the_choice(profile_name):
    result = recommend(hardware(profile_name))
    why = result["why"]
    assert len(why) >= 3
    assert why[0].startswith("Largest model that fits")
    joined = " ".join(why)
    assert "Memory: weights" in joined
    assert "KV cache" in joined
    assert "runtime overhead" in joined
    assert "Layers:" in joined
    assert "bits/weight" in joined
    expected_verdict = EXPECTED[profile_name][2]
    assert f"Verdict: {expected_verdict}" in joined


@pytest.mark.parametrize("profile_name", PROFILE_NAMES)
def test_alternatives_cover_the_rest_of_the_catalog(profile_name):
    result = recommend(hardware(profile_name))
    winner_id = result["recommended"]["model_id"]
    alts = result["alternatives"]
    assert len(alts) == 4  # 5 catalog models x 1 quantization - winner
    assert all(a["why_not"] for a in alts)
    seen = {winner_id} | {a["model_id"] for a in alts}
    assert seen == set(ALL_MODEL_IDS)
    assert result["considered"] == 5
    assert result["fit_candidates"] == 5


def test_why_phrases_per_profile():
    # 4 GB laptop winner is Gemma 2B (2.61B) because it fits fully in VRAM.
    r = recommend(hardware("laptop-16gb-4gb-vram"))
    assert "fits fully in VRAM" in r["why"][0]
    # Alternatives order: TinyLlama (1.1B, full GPU), Qwen (0.49B, full GPU),
    # then Phi-3 (3.82B, partial), Llama (1.24B, partial).
    alts = r["alternatives"]
    assert [a["model_id"] for a in alts] == [
        "tinyllama-1.1b-chat", "qwen2.5-0.5b-instruct",
        "phi-3-mini-4k-instruct", "llama-3.2-1b-instruct",
    ]
    assert "smaller model" in alts[0]["why_not"]
    assert "slower tier" in alts[2]["why_not"]
    assert "slower tier" in alts[3]["why_not"]

    # CPU-only winner is the largest model that fits in RAM.
    r = recommend(hardware("cpu-only-8gb"))
    assert "usable RAM" in r["why"][0]
    assert "(CPU only" in r["why"][0]
    assert r["why"][0].startswith("Largest model that fits in 7.20 GB")

    # Apple unified memory winner runs all layers from shared memory.
    r = recommend(hardware("apple-m-16gb-unified"))
    assert "shared unified memory" in r["why"][0]
    assert "14.40 GB" in r["why"][0]

    # 8 GB laptop winner fits fully in 7.20 GB usable VRAM.
    r = recommend(hardware("laptop-16gb-8gb-vram"))
    assert "fits fully in VRAM" in r["why"][0]
    assert "7.20 GB" in r["why"][0]


# --------------------------------------------------------------------------- #
# Ranking rules, synthetic catalogs
# --------------------------------------------------------------------------- #

def _synthetic_model(
    model_id="test-model",
    parameters_b=1.0,
    quantizations=("Q2_K", "Q4_K_M"),
    layers=16,
    kv_heads=4,
    head_dim=64,
    context_size=2048,
):
    return {
        "id": model_id,
        "name": model_id,
        "size_gb": 0.6,
        "quantizations": list(quantizations),
        "context_size": context_size,
        "parameters_b": parameters_b,
        "architecture": {
            "layers": layers,
            "hidden_size": 1024,
            "attention_heads": 8,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
        },
    }


def test_runs_well_beats_larger_model_that_needs_offload():
    # On the 4 GB laptop: TinyLlama 1.1B runs fully in VRAM; Phi-3 3.82B
    # needs partial offload (31/32 layers). "Runs well" is preferred even
    # though Phi-3 is larger.
    catalog = {"models": [
        m for m in load_catalog()["models"]
        if m["id"] in ("tinyllama-1.1b-chat", "phi-3-mini-4k-instruct")
    ]}
    result = recommend(hardware("laptop-16gb-4gb-vram"), catalog=catalog)
    assert result["recommended"]["model_id"] == "tinyllama-1.1b-chat"
    assert result["alternatives"][0]["model_id"] == "phi-3-mini-4k-instruct"
    assert "slower tier" in result["alternatives"][0]["why_not"]


def test_highest_quality_quantization_that_fits_is_chosen():
    # Model: 1.0B params, 16 layers, 4 kv_heads, head_dim 64, ctx 2048.
    # KV = 2 x 16 x 2048 x 4 x 64 x 2 = 33,554,432 B = 0.03125 GiB.
    # Q4_K_M: weights = 1B x 4.8/8 = 600,000,000 B = 0.5588 GiB;
    #         weights + KV = 0.5900 <= 3.5996 usable VRAM -> Runs well.
    # Q2_K:   weights = 1B x 2.6/8 = 325,000,000 B = 0.3026 GiB;
    #         weights + KV = 0.3339 <= 3.5996 -> Runs well.
    # Both fit, so the higher-quality Q4_K_M (4.8 bits/weight) wins.
    catalog = {"models": [_synthetic_model()]}
    result = recommend(hardware("laptop-16gb-4gb-vram"), catalog=catalog)
    rec = result["recommended"]
    assert rec["quantization"] == "Q4_K_M"
    assert rec["bits_per_weight"] == 4.8
    assert len(result["alternatives"]) == 1
    alt = result["alternatives"][0]
    assert alt["quantization"] == "Q2_K"
    assert "lower-quality quantization" in alt["why_not"]


def test_lower_quantization_is_chosen_when_higher_does_not_fit():
    # CPU-only machine with 1.0 GB total RAM -> usable RAM = 0.9 GiB.
    # Q4_K_M: 0.5588 + 0.03125 + 0.5 overhead = 1.0900 > 0.9 -> Won't fit.
    # Q2_K:   0.3026 + 0.03125 + 0.5 overhead = 0.8339 <= 0.9 -> CPU only.
    catalog = {"models": [_synthetic_model()]}
    hw = {"gpu": None, "ram": {"total_gb": 1.0}}
    result = recommend(hw, catalog=catalog)
    rec = result["recommended"]
    assert rec["quantization"] == "Q2_K"
    assert rec["verdict"] == "Runs with offload, slower"
    assert rec["mode"] == "cpu_only"
    joined = " ".join(result["why"])
    assert "Q4_K_M did not fit" in joined
    assert "Q2_K (2.6 bits/weight)" in joined


def test_wont_fit_models_are_never_recommended_or_ranked():
    # A 500B model cannot fit anywhere in the 16 GB laptop profile.
    giant = _synthetic_model(
        model_id="giant-500b", parameters_b=500.0, quantizations=("Q4_K_M",))
    tiny = _synthetic_model(
        model_id="tiny-1b", parameters_b=1.0, quantizations=("Q4_K_M",))
    catalog = {"models": [giant, tiny]}
    result = recommend(hardware("laptop-16gb-4gb-vram"), catalog=catalog)
    assert result["recommended"]["model_id"] == "tiny-1b"
    assert [a["model_id"] for a in result["alternatives"]] == []
    assert result["considered"] == 2
    assert result["fit_candidates"] == 1


def test_no_fit_returns_none_with_reason():
    hw = {"gpu": None, "ram": {"total_gb": 0.1}}
    result = recommend(hw)
    assert result["recommended"] is None
    assert result["fit_candidates"] == 0
    assert result["alternatives"] == []
    assert "No catalog model fits" in result["why"][0]
    text = format_recommendation(result, profile="tiny")
    assert "Recommended: none" in text
    assert "No catalog model fits" in text


def test_ranking_order_is_deterministic():
    # cpu-only-8gb: all five run CPU-only -> ranked by size descending.
    ranked = rank_candidates(hardware("cpu-only-8gb"))
    assert [c["model_id"] for c in ranked] == [
        "phi-3-mini-4k-instruct",
        "gemma-2-2b-it",
        "llama-3.2-1b-instruct",
        "tinyllama-1.1b-chat",
        "qwen2.5-0.5b-instruct",
    ]
    assert all(c["mode"] == "cpu_only" for c in ranked)


def test_moe_recommendation_explains_total_vs_active_parameters():
    # Mixtral-like MoE: total 46.7B, active 12.9B, 32 layers, 8 kv_heads,
    # head_dim 128, ctx 32768, Q4_K_M:
    #   weights = 46.7B x 4.8/8 = 26.0957 GiB; active = 7.2084 GiB
    #   KV = 2 x 32 x 32768 x 8 x 128 x 2 = 4.0 GiB
    #   total = 26.0957 + 4.0 + 0.5 = 30.5957 GiB <= 43.20 usable VRAM
    #   -> Runs well on the 48 GB workstation.
    moe = {
        "id": "mixtral-test",
        "name": "Mixtral test",
        "size_gb": 26.0,
        "quantizations": ["Q4_K_M"],
        "context_size": 32768,
        "parameters_total_b": 46.7,
        "parameters_active_b": 12.9,
        "is_moe": True,
        "architecture": {
            "layers": 32, "hidden_size": 4096, "attention_heads": 32,
            "kv_heads": 8, "head_dim": 128,
        },
    }
    result = recommend(hardware("workstation-64gb-48gb-vram"),
                       catalog={"models": [moe]})
    rec = result["recommended"]
    assert rec["model_id"] == "mixtral-test"
    assert rec["moe"] is True
    assert rec["verdict"] == "Runs well"
    moe_line = [w for w in result["why"] if w.startswith("MoE:")]
    assert len(moe_line) == 1
    assert "46.7B" in moe_line[0]
    assert "12.9B" in moe_line[0]


# --------------------------------------------------------------------------- #
# Text formatting
# --------------------------------------------------------------------------- #

class TestFormatting(unittest.TestCase):
    def test_format_contains_all_sections(self):
        result = recommend(hardware("laptop-16gb-4gb-vram"))
        text = format_recommendation(result, profile="laptop-16gb-4gb-vram")
        self.assertIn("Hardware: profile laptop-16gb-4gb-vram", text)
        self.assertIn("usable VRAM 3.60 GB, usable RAM 14.40 GB", text)
        self.assertIn(
            "Recommended: Gemma 2 2B Instruct (gemma-2-2b-it) - Q4_K_M, "
            "8192 tokens", text)
        self.assertIn("Verdict: Runs well (full GPU offload)", text)
        self.assertIn(
            "Memory: weights 1.46 GB + KV cache 0.81 GB + runtime overhead "
            "0.50 GB = 2.77 GB", text)
        self.assertIn("Layers: 26 on GPU / 0 in RAM of 26 total", text)
        self.assertIn("Why:", text)
        self.assertIn("Largest model that fits fully in VRAM", text)
        self.assertIn("Alternatives considered:", text)
        self.assertIn("TinyLlama 1.1B Chat", text)
        self.assertIn("Note: all values are estimates", text)

    def test_format_cpu_only_profile(self):
        result = recommend(hardware("cpu-only-8gb"))
        text = format_recommendation(result, profile="cpu-only-8gb")
        self.assertIn(
            "Recommended: Phi-3 Mini 4K Instruct (phi-3-mini-4k-instruct) - "
            "Q4_K_M, 4096 tokens", text)
        self.assertIn("Verdict: Runs with offload, slower (CPU only)", text)
        self.assertIn("Layers: 0 on GPU / 32 in RAM of 32 total", text)


# --------------------------------------------------------------------------- #
# Unified CLI (`edgeforge recommend`)
# --------------------------------------------------------------------------- #

class TestEdgeforgeCli(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = edgeforge_main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_cli_text_output(self):
        rc, out, err = self.run_cli(
            ["recommend", "--profile", "laptop-16gb-4gb-vram"])
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertIn("Recommended: Gemma 2 2B Instruct", out)
        self.assertIn("Verdict: Runs well (full GPU offload)", out)
        self.assertIn("Why:", out)
        self.assertIn("Alternatives considered:", out)

    def test_cli_json_output(self):
        rc, out, err = self.run_cli(
            ["recommend", "--profile", "apple-m-16gb-unified", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["profile"], "apple-m-16gb-unified")
        self.assertEqual(data["recommended"]["model_id"],
                         "phi-3-mini-4k-instruct")
        self.assertEqual(data["recommended"]["mode"], "unified")
        self.assertEqual(
            data["recommended"]["estimate"]["estimate"], True)
        self.assertEqual(len(data["alternatives"]), 4)
        self.assertTrue(data["why"])

    def test_cli_unknown_profile_returns_2(self):
        rc, out, err = self.run_cli(
            ["recommend", "--profile", "no-such-profile"])
        self.assertEqual(rc, 2)
        self.assertIn("unknown profile", err)
        self.assertIn("cpu-only-8gb", err)

    def test_cli_no_command_prints_help_and_returns_2(self):
        rc, out, err = self.run_cli([])
        self.assertEqual(rc, 2)
        self.assertIn("recommend", out)

    def test_module_invocation_via_subprocess(self):
        proc = subprocess.run(
            [sys.executable, "-m", "cli.edgeforge", "recommend",
             "--profile", "laptop-16gb-8gb-vram", "--json"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["recommended"]["model_id"],
                         "phi-3-mini-4k-instruct")


if __name__ == "__main__":
    unittest.main()
