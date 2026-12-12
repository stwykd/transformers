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
"""PyTorch AionInstruct model."""

import torch
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, RopeParameters
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from ..qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
)


@auto_docstring(checkpoint="microsoft/Aion-1.0-Instruct-2.3B")
@strict
class AionInstructConfig(PreTrainedConfig):
    r"""
    layer_types (`list[str]`, *optional*):
        Attention pattern for each decoder layer, where each entry is `"full_attention"` or `"sliding_attention"`.
        When omitted, defaults to the 28-layer hybrid layout of `microsoft/Aion-1.0-Instruct-2.3B` (7 full-attention
        layers at indices 2, 3, 4, 9, 13, 15, and 16 and 21 sliding-window layers elsewhere) whenever
        `num_hidden_layers == 28` and `sliding_window` is set; otherwise defaults to `"full_attention"` in every
        layer.
    rope_parameters (`RopeParameters` or `dict`, *optional*):
        Rotary position embedding settings keyed by attention layer type (`"full_attention"` and/or
        `"sliding_attention"`). Passing a single un-nested dictionary applies those parameters to every active layer
        type; mixing layer-type keys and flat RoPE keys is disallowed. Missing active layer types default to unscaled
        RoPE with `default_theta`. When omitted, `"full_attention"` defaults to YaRN (`factor=16.0`,
        `original_max_position_embeddings=2048`, `beta_fast=32.0`, `beta_slow=1.0`, `rope_theta=32000.0`) and
        `"sliding_attention"` defaults to unscaled RoPE (`rope_theta=32000.0`).

    ```python
    >>> from transformers import AionInstructConfig, AionInstructModel

    >>> # Initializing an AionInstruct configuration
    >>> configuration = AionInstructConfig()

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = AionInstructModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "aion_instruct"
    default_theta = 32_000.0
    _VALID_LAYER_TYPES = frozenset(("full_attention", "sliding_attention"))
    _DEFAULT_FULL_ATTENTION_LAYERS = frozenset((2, 3, 4, 9, 13, 15, 16))
    _DEFAULT_YARN_ROPE_PARAMETERS = {
        "rope_type": "yarn",
        "factor": 16.0,
        "original_max_position_embeddings": 2048,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
    }
    _FROM_DICT_OVERRIDE_KEYS = frozenset(
        (
            "rope_parameters",
            "rope_scaling",
            "rope_theta",
            "partial_rotary_factor",
            "layer_types",
            "num_hidden_layers",
            "sliding_window",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
        )
    )

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.q_norm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.k_norm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    vocab_size: int = 200029
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 28
    num_attention_heads: int = 24
    num_key_value_heads: int | None = 8
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = True
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    sliding_window: int | None = 2048
    layer_types: list[str] | None = None
    pad_token_id: int | None = 199999
    bos_token_id: int | None = 199999
    eos_token_id: int | list[int] | None = 200020

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Apply structural and RoPE overrides before construction so normalization and @strict validation run on them.
        override_keys = [key for key in cls._FROM_DICT_OVERRIDE_KEYS if key in kwargs]
        if override_keys:
            config_dict = dict(config_dict)
            for key in override_keys:
                config_dict[key] = kwargs.pop(key)
            if (
                "num_hidden_layers" in override_keys
                and "layer_types" not in override_keys
                and isinstance(config_dict.get("layer_types"), list)
                and isinstance(config_dict["num_hidden_layers"], int)
                and 0 < config_dict["num_hidden_layers"] <= len(config_dict["layer_types"])
            ):
                config_dict["layer_types"] = config_dict["layer_types"][: config_dict["num_hidden_layers"]]
        return super().from_dict(config_dict, **kwargs)

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            if self.num_hidden_layers == 28 and self.sliding_window is not None:
                self.layer_types = [
                    "full_attention" if idx in self._DEFAULT_FULL_ATTENTION_LAYERS else "sliding_attention"
                    for idx in range(self.num_hidden_layers)
                ]
            else:
                self.layer_types = ["full_attention"] * self.num_hidden_layers
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        legacy_scaling = kwargs.pop("rope_scaling", None)
        base_theta = kwargs.pop("rope_theta", self.default_theta)
        partial_rotary_factor = kwargs.pop("partial_rotary_factor", None)
        if partial_rotary_factor is not None and float(partial_rotary_factor) != 1.0:
            raise ValueError(
                f"AionInstruct does not support partial RoPE; expected `partial_rotary_factor=1.0`, "
                f"got {partial_rotary_factor}."
            )

        raw_params = self.rope_parameters
        if raw_params is None:
            per_type = {
                "full_attention": dict(self._DEFAULT_YARN_ROPE_PARAMETERS),
                "sliding_attention": {"rope_type": "default"},
            }
        elif isinstance(raw_params, dict):
            layer_keys = set(raw_params) & self._VALID_LAYER_TYPES
            other_keys = set(raw_params) - self._VALID_LAYER_TYPES
            if layer_keys and other_keys:
                raise ValueError(
                    f"`rope_parameters` cannot mix layer-type keys ({sorted(layer_keys)}) with "
                    f"top-level keys ({sorted(other_keys)})."
                )
            if layer_keys:
                per_type = {
                    layer_type: dict(params) if params is not None else {"rope_type": "default"}
                    for layer_type, params in raw_params.items()
                }
            else:
                per_type = {layer_type: dict(raw_params) for layer_type in self._VALID_LAYER_TYPES}
        else:
            raise ValueError(f"`rope_parameters` must be a dict or None, got {type(raw_params).__name__}.")

        # Legacy `rope_scaling` applies only to full-attention layers, leaving sliding-window layers unscaled.
        if legacy_scaling is not None:
            if not isinstance(legacy_scaling, dict):
                raise ValueError(f"`rope_scaling` must be a dict, got {type(legacy_scaling).__name__}.")
            scaling_layer_keys = set(legacy_scaling) & self._VALID_LAYER_TYPES
            scaling_other_keys = set(legacy_scaling) - self._VALID_LAYER_TYPES
            if scaling_layer_keys and scaling_other_keys:
                raise ValueError(
                    f"`rope_scaling` cannot mix layer-type keys ({sorted(scaling_layer_keys)}) with "
                    f"top-level keys ({sorted(scaling_other_keys)})."
                )
            if scaling_layer_keys:
                for layer_type, params in legacy_scaling.items():
                    per_type[layer_type] = dict(params) if params is not None else {"rope_type": "default"}
            else:
                per_type["full_attention"] = dict(legacy_scaling)

        active_layer_types = sorted(set(self.layer_types))
        normalized = {}
        for layer_type in active_layer_types:
            params = dict(per_type.get(layer_type) or {"rope_type": "default"})
            params.setdefault("rope_theta", base_theta)
            normalized[layer_type] = params

        self.rope_parameters = normalized
        self.standardize_rope_params()
        return kwargs

    def validate_rope(self):
        """Validate per-layer-type RoPE settings and reject unsupported partial rotary factors."""
        super().validate_rope()
        if not self.rope_parameters:
            return
        active_layer_types = sorted(set(self.layer_types))
        if not isinstance(self.rope_parameters, dict) or not set(active_layer_types).issubset(self.rope_parameters):
            missing = sorted(set(active_layer_types) - set(self.rope_parameters or {}))
            raise ValueError(
                f"`rope_parameters` must provide entries for all active `layer_types` ({active_layer_types}); "
                f"missing {missing}."
            )
        for layer_type in active_layer_types:
            params = self.rope_parameters[layer_type]
            if not isinstance(params, dict):
                raise ValueError(f"`rope_parameters[{layer_type!r}]` must be a dict, got {type(params).__name__}.")
            partial_rotary_factor = params.get("partial_rotary_factor")
            if partial_rotary_factor is not None and float(partial_rotary_factor) != 1.0:
                raise ValueError(
                    f"AionInstruct does not support partial RoPE; expected `partial_rotary_factor=1.0` "
                    f"for {layer_type!r}, got {partial_rotary_factor}."
                )

    def validate_architecture(self):
        """Validate attention head divisibility and sliding-window configuration."""
        super().validate_architecture()
        if self.num_attention_heads <= 0:
            raise ValueError(f"`num_attention_heads` must be positive, got {self.num_attention_heads}.")
        if self.num_key_value_heads <= 0:
            raise ValueError(f"`num_key_value_heads` must be positive, got {self.num_key_value_heads}.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"`num_attention_heads` ({self.num_attention_heads}) must be divisible by "
                f"`num_key_value_heads` ({self.num_key_value_heads})."
            )
        if "sliding_attention" in self.layer_types and (self.sliding_window is None or self.sliding_window <= 0):
            raise ValueError(
                f"`sliding_window` must be a positive integer when `layer_types` includes "
                f"'sliding_attention', got {self.sliding_window}."
            )

    def validate_layer_type(self):
        """Restrict `layer_types` entries to full and sliding-window attention."""
        super().validate_layer_type()
        invalid = sorted(set(self.layer_types) - self._VALID_LAYER_TYPES)
        if invalid:
            raise ValueError(
                f"Unsupported `layer_types` {invalid}; expected values from {sorted(self._VALID_LAYER_TYPES)}."
            )


class AionInstructRMSNorm(Qwen3RMSNorm):
    pass


class AionInstructMLP(Qwen3MLP):
    pass


class AionInstructRotaryEmbedding(Gemma3RotaryEmbedding):
    # Re-annotate `config` so modular conversion binds `AionInstructConfig` instead of `AionInstructTextConfig`.
    def __init__(self, config: AionInstructConfig):
        super().__init__(config)

    @staticmethod
    def compute_default_rope_parameters(
        config: AionInstructConfig, layer_type: str | None = None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        return super().compute_default_rope_parameters(config, layer_type)


class AionInstructAttention(Qwen3Attention):
    pass


class AionInstructDecoderLayer(Qwen3DecoderLayer):
    pass


class AionInstructPreTrainedModel(Qwen3PreTrainedModel):
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, AionInstructRotaryEmbedding):
            for layer_type in module.layer_types:
                rope_init_fn = module.compute_default_rope_parameters
                if module.rope_type[layer_type] != "default":
                    rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type[layer_type]]
                inv_freq, _ = rope_init_fn(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), inv_freq)


class AionInstructModel(Qwen3Model):
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in self.rotary_emb.layer_types
        }

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_type = self.config.layer_types[i]
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings[layer_type],
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
        )


class AionInstructForCausalLM(Qwen3ForCausalLM):
    def forward(
        self,
        **super_kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, AionInstructForCausalLM

        >>> model = AionInstructForCausalLM.from_pretrained("microsoft/Aion-1.0-Instruct-2.3B")
        >>> tokenizer = AutoTokenizer.from_pretrained("microsoft/Aion-1.0-Instruct-2.3B")

        >>> messages = [{"role": "user", "content": "Write a haiku about the sea."}]
        >>> inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        >>> outputs = model.generate(**inputs, max_new_tokens=64)
        >>> print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
        ```"""
        return super().forward(**super_kwargs)


__all__ = [
    "AionInstructConfig",
    "AionInstructPreTrainedModel",
    "AionInstructModel",
    "AionInstructForCausalLM",
]
