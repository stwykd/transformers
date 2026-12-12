<!--Copyright 2026 Microsoft and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
compliance with the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-12.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
        <img alt="Tensor parallelism" src="https://img.shields.io/badge/Tensor%20parallelism-06b6d4?style=flat&logoColor=white">
    </div>
</div>

# AionInstruct

AionInstruct ([microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B)) is a 2.3B-parameter decoder-only language model developed by Microsoft.

Key architectural features:

- **Grouped-query attention with QK normalization**: 24 query heads and 8 key/value heads (`head_dim=128`), with per-head RMSNorm applied to queries and keys before rotary position embeddings.
- **Hybrid sliding-window and full attention**: 28 decoder layers combining 21 sliding-window attention layers (`sliding_window=2048`) and 7 full-attention layers.
- **Per-layer-type RoPE**: full-attention layers use YaRN rotary scaling (`factor=16.0` over `original_max_position_embeddings=2048`, supporting up to 32,768 tokens), while sliding-window layers keep unscaled RoPE (`rope_theta=32000`).
- **SwiGLU MLP and tied embeddings**: gated SiLU feed-forward layers (`intermediate_size=8192`) and tied input/output token embeddings (`vocab_size=200029`).

> [!TIP]
> Format prompts with `tokenizer.apply_chat_template(..., add_generation_prompt=True)` and load weights in `torch.bfloat16` (the checkpoint's native dtype). For batched generation, set `tokenizer.padding_side = "left"`.

The example below demonstrates how to generate text with [`AutoModelForCausalLM`] or [`Pipeline`].

<hfoptions id="usage">
<hfoption id="AutoModelForCausalLM">

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


checkpoint = "microsoft/Aion-1.0-Instruct-2.3B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Write a haiku about the sea."}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

</hfoption>
<hfoption id="Pipeline">

```python
import torch
from transformers import pipeline


pipe = pipeline(
    task="text-generation",
    model="microsoft/Aion-1.0-Instruct-2.3B",
    dtype=torch.bfloat16,
    device_map="auto",
)
messages = [{"role": "user", "content": "Write a haiku about the sea."}]
print(pipe(messages, max_new_tokens=64)[0]["generated_text"][-1]["content"])
```

</hfoption>
</hfoptions>

## AionInstructConfig

[[autodoc]] AionInstructConfig

## AionInstructModel

[[autodoc]] AionInstructModel
    - forward

## AionInstructForCausalLM

[[autodoc]] AionInstructForCausalLM
    - forward
