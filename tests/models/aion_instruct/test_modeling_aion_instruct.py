# Copyright 2026 Microsoft and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing suite for the PyTorch AionInstruct model."""

import tempfile
import unittest

from huggingface_hub.errors import StrictDataclassClassValidationError

from transformers import AutoConfig, AutoTokenizer, is_torch_available
from transformers.testing_utils import cleanup, require_torch, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import AionInstructConfig, AionInstructForCausalLM, AionInstructModel


class AionInstructModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = AionInstructModel

    small_config_overrides = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "sliding_window": 32,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 1000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 1000.0},
        },
        "tie_word_embeddings": True,
        "attention_probs_dropout_prob": 0.0,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }


@require_torch
class AionInstructModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = AionInstructModelTester

    def _small_config_kwargs(self, **overrides):
        kwargs = {
            "vocab_size": 97,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        }
        kwargs.update(overrides)
        return kwargs

    def test_per_layer_type_rope_yarn_vs_default(self):
        config = self.model_tester.get_config()
        self.assertEqual(config.rope_parameters["full_attention"]["rope_type"], "yarn")
        self.assertEqual(config.rope_parameters["sliding_attention"], {"rope_type": "default", "rope_theta": 1000.0})

        # Un-nested dict applies to every active layer type
        flat_config = AionInstructConfig(
            **self._small_config_kwargs(rope_parameters={"rope_type": "default", "rope_theta": 500.0})
        )
        self.assertEqual(
            flat_config.rope_parameters,
            {
                "full_attention": {"rope_type": "default", "rope_theta": 500.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 500.0},
            },
        )

        # Partial dict fills missing layer types with unscaled default RoPE
        partial_config = AionInstructConfig(
            **self._small_config_kwargs(
                rope_parameters={"full_attention": dict(config.rope_parameters["full_attention"])}
            )
        )
        self.assertEqual(
            partial_config.rope_parameters["sliding_attention"],
            {"rope_type": "default", "rope_theta": AionInstructConfig.default_theta},
        )

        model = AionInstructForCausalLM(config).to(torch_device).eval()
        rotary = model.model.rotary_emb
        self.assertEqual(rotary.rope_type, {"full_attention": "yarn", "sliding_attention": "default"})
        self.assertEqual(rotary.sliding_attention_attention_scaling, 1.0)
        self.assertGreater(rotary.full_attention_attention_scaling, 1.0)
        self.assertFalse(torch.equal(rotary.full_attention_inv_freq, rotary.sliding_attention_inv_freq))

        x = torch.randn(1, 20, config.hidden_size, device=torch_device)
        position_ids = torch.arange(20, device=torch_device).unsqueeze(0)
        cos_full, sin_full = rotary(x, position_ids, "full_attention")
        cos_sliding, sin_sliding = rotary(x, position_ids, "sliding_attention")
        self.assertFalse(torch.allclose(cos_full, cos_sliding))
        self.assertFalse(torch.allclose(sin_full, sin_sliding))

    def test_legacy_rope_scaling_applies_to_full_attention_only(self):
        config = AionInstructConfig(
            **self._small_config_kwargs(
                rope_theta=1000.0,
                rope_scaling={
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 32,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                },
            )
        )
        self.assertEqual(config.rope_parameters["full_attention"]["rope_type"], "yarn")
        self.assertEqual(config.rope_parameters["full_attention"]["factor"], 4.0)
        self.assertEqual(config.rope_parameters["sliding_attention"], {"rope_type": "default", "rope_theta": 1000.0})

    def test_config_validation(self):
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "num_hidden_layers"):
            AionInstructConfig(**self._small_config_kwargs(num_hidden_layers=2, layer_types=["full_attention"]))
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "chunked_attention"):
            AionInstructConfig(**self._small_config_kwargs(num_hidden_layers=1, layer_types=["chunked_attention"]))
        for bad_window in (None, 0, -4):
            with self.subTest(sliding_window=bad_window):
                with self.assertRaisesRegex(StrictDataclassClassValidationError, "sliding_window"):
                    AionInstructConfig(
                        **self._small_config_kwargs(
                            num_hidden_layers=1, layer_types=["sliding_attention"], sliding_window=bad_window
                        )
                    )
        for bad_kv_heads in (0, -2, 3):
            with self.subTest(num_key_value_heads=bad_kv_heads):
                with self.assertRaisesRegex(StrictDataclassClassValidationError, "num_key_value_heads"):
                    AionInstructConfig(
                        **self._small_config_kwargs(num_attention_heads=4, num_key_value_heads=bad_kv_heads)
                    )
        with self.assertRaisesRegex(ValueError, "cannot mix layer-type keys"):
            AionInstructConfig(
                **self._small_config_kwargs(
                    rope_parameters={"full_attention": {"rope_type": "default"}, "rope_theta": 1000.0}
                )
            )
        with self.assertRaisesRegex(ValueError, "partial_rotary_factor"):
            AionInstructConfig(**self._small_config_kwargs(partial_rotary_factor=0.5))
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "partial_rotary_factor"):
            AionInstructConfig(
                **self._small_config_kwargs(
                    rope_parameters={
                        "full_attention": {"rope_type": "default", "rope_theta": 1000.0, "partial_rotary_factor": 0.5},
                        "sliding_attention": {"rope_type": "default", "rope_theta": 1000.0},
                    }
                )
            )

    def test_config_save_and_auto_load_with_overrides(self):
        config = self.model_tester.get_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)

            loaded = AutoConfig.from_pretrained(tmpdir)
            self.assertIsInstance(loaded, AionInstructConfig)
            self.assertEqual(loaded.rope_parameters, config.rope_parameters)
            self.assertEqual(loaded.layer_types, config.layer_types)
            self.assertEqual(loaded.sliding_window, config.sliding_window)

            # Flat rope_parameters override normalizes cleanly and builds a working model
            flat_override = AutoConfig.from_pretrained(
                tmpdir, rope_parameters={"rope_type": "default", "rope_theta": 500.0}
            )
            self.assertEqual(
                flat_override.rope_parameters,
                {
                    "full_attention": {"rope_type": "default", "rope_theta": 500.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 500.0},
                },
            )
            _ = AionInstructForCausalLM(flat_override)

            # Truncating num_hidden_layers slices layer_types and trims rope_parameters
            truncated = AutoConfig.from_pretrained(tmpdir, num_hidden_layers=1)
            self.assertEqual(truncated.layer_types, ["sliding_attention"])
            self.assertEqual(list(truncated.rope_parameters.keys()), ["sliding_attention"])
            _ = AionInstructForCausalLM(truncated)

            # Increasing num_hidden_layers past saved layer_types fails validation
            with self.assertRaisesRegex(StrictDataclassClassValidationError, "num_hidden_layers"):
                AutoConfig.from_pretrained(tmpdir, num_hidden_layers=5)

            # Disabling sliding_window fails when sliding layers remain, succeeds when switched to full attention
            with self.assertRaisesRegex(StrictDataclassClassValidationError, "sliding_window"):
                AutoConfig.from_pretrained(tmpdir, sliding_window=None)
            full_only = AutoConfig.from_pretrained(
                tmpdir, sliding_window=None, layer_types=["full_attention", "full_attention"]
            )
            self.assertIsNone(full_only.sliding_window)
            self.assertEqual(list(full_only.rope_parameters.keys()), ["full_attention"])

    def test_sliding_window_limits_receptive_field(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config.num_hidden_layers = 3
        config.sliding_window = 4
        config.layer_types = ["sliding_attention"] * 3
        config._attn_implementation = "eager"
        model = AionInstructForCausalLM(config).to(torch_device).eval()

        input_ids = torch.randint(2, config.vocab_size, (1, 12), device=torch_device)
        changed = input_ids.clone()
        changed[0, 0] = (input_ids[0, 0] + 1) % (config.vocab_size - 2) + 2
        with torch.no_grad():
            logits_a = model(input_ids).logits
            logits_b = model(changed).logits
        # Three sliding layers with window=4 propagate token 0 up to position 3 * (4 - 1) = 9.
        self.assertFalse(torch.allclose(logits_a[0, 9], logits_b[0, 9]))
        torch.testing.assert_close(logits_a[0, 10:], logits_b[0, 10:], rtol=0, atol=0)

    def test_sdpa_eager_parity_beyond_sliding_window(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config.sliding_window = 6
        model_eager = AionInstructForCausalLM(config).to(torch_device).eval()
        model_eager.set_attn_implementation("eager")

        model_sdpa = AionInstructForCausalLM(config).to(torch_device).eval()
        model_sdpa.load_state_dict(model_eager.state_dict())
        model_sdpa.set_attn_implementation("sdpa")

        # Sequence length 40 exceeds sliding_window=6 and exercises YaRN beyond original_max_position_embeddings=32.
        input_ids = torch.randint(2, config.vocab_size, (2, 40), device=torch_device)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[1, :5] = 0

        with torch.no_grad():
            logits_eager = model_eager(input_ids, attention_mask=attention_mask).logits
            logits_sdpa = model_sdpa(input_ids, attention_mask=attention_mask).logits

        valid = attention_mask.bool()
        torch.testing.assert_close(logits_sdpa[valid], logits_eager[valid], rtol=1e-4, atol=1e-4)

    def test_cached_greedy_generation_matches_full_forward(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config.sliding_window = 6
        model = AionInstructForCausalLM(config).to(torch_device).eval()
        self.assertEqual(model.lm_head.weight.data_ptr(), model.model.embed_tokens.weight.data_ptr())

        prompt_ids = torch.randint(2, config.vocab_size, (2, 10), device=torch_device)
        with torch.no_grad():
            generated = model.generate(prompt_ids, max_new_tokens=10, do_sample=False, eos_token_id=None)
            full_logits = model(generated, use_cache=False).logits[:, prompt_ids.shape[1] - 1 : -1]

        self.assertTrue(torch.equal(full_logits.argmax(-1), generated[:, prompt_ids.shape[1] :]))

    def test_packed_sequences_isolated_by_position_ids(self):
        for attn_implementation in ("sdpa", "eager"):
            with self.subTest(attn_implementation=attn_implementation):
                torch.manual_seed(0)
                config = self.model_tester.get_config()
                config.sliding_window = 4
                model = AionInstructForCausalLM(config).to(torch_device).eval()
                model.set_attn_implementation(attn_implementation)

                first = torch.randint(2, config.vocab_size, (1, 7), device=torch_device)
                second = torch.randint(2, config.vocab_size, (1, 11), device=torch_device)
                position_ids = torch.cat([torch.arange(7), torch.arange(11)]).unsqueeze(0).to(torch_device)
                with torch.no_grad():
                    packed = model(
                        torch.cat([first, second], dim=1), position_ids=position_ids, use_cache=False
                    ).logits
                    torch.testing.assert_close(
                        packed[:, :7], model(first, use_cache=False).logits, rtol=1e-4, atol=1e-4
                    )
                    torch.testing.assert_close(
                        packed[:, 7:], model(second, use_cache=False).logits, rtol=1e-4, atol=1e-4
                    )


@require_torch
class AionInstructIntegrationTest(unittest.TestCase):
    CHECKPOINT = "microsoft/Aion-1.0-Instruct-2.3B"
    REVISION = "c29e95f3e7ad3df7f539aba7c362d3f654091563"

    def setUp(self):
        cleanup(torch_device, gc_collect=True)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    @slow
    def test_model_2_3b_logits_and_generation(self):
        tokenizer = AutoTokenizer.from_pretrained(self.CHECKPOINT, revision=self.REVISION)
        model = AionInstructForCausalLM.from_pretrained(
            self.CHECKPOINT,
            revision=self.REVISION,
            dtype=torch.bfloat16,
            device_map="auto",
            use_kernels=False,
        ).eval()

        # Short chat prompt: verify last-token logits slice and exact greedy response
        messages = [{"role": "user", "content": "What is the largest planet in the solar system? Answer in one word."}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        with torch.no_grad():
            logits = model(inputs["input_ids"]).logits[0, -1, :8].float().cpu()
            outputs = model.generate(**inputs, max_new_tokens=16, do_sample=False)

        expected_slice = torch.tensor([5.4062, 11.4375, 9.5, 8.125, 5.5, 6.7812, 6.9375, 9.625])
        torch.testing.assert_close(logits, expected_slice, rtol=1e-2, atol=0.1)

        response = tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        self.assertEqual(response, "Jupiter")

        # Long prompt (> sliding_window=2048 and > YaRN original_max_position_embeddings=2048)
        paragraph = (
            "The lighthouse keeper logged the weather every evening: wind direction, cloud cover, the height of the "
            "swell, and the names of the ships that passed. Over forty years the logbooks filled a whole shelf, and "
            "together they record how the storms of the northern coast grew more frequent in the later decades. "
        )
        long_messages = [
            {
                "role": "user",
                "content": paragraph * 45 + "\nAnswer in one word: what did the lighthouse keeper log every evening?",
            }
        ]
        long_inputs = tokenizer.apply_chat_template(
            long_messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        prompt_len = long_inputs["input_ids"].shape[1]
        self.assertGreater(prompt_len, model.config.sliding_window)
        self.assertGreater(
            prompt_len, model.config.rope_parameters["full_attention"]["original_max_position_embeddings"]
        )

        with torch.no_grad():
            long_outputs = model.generate(**long_inputs, max_new_tokens=16, do_sample=False)
        long_response = tokenizer.decode(long_outputs[0, prompt_len:], skip_special_tokens=True).strip()
        self.assertEqual(long_response, "wind direction, cloud cover, the height of the swell, and the names of")
