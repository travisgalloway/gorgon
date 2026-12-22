"""Shared instruct SFT corpus driver (#95): builds the response-masked Qwen-ChatML records under
the `shared/sft/` prefix. Offline via the checked-in handauthored set + ByteTokenizer (no backend,
no network).
"""

import json

from src.data.chat_template import IM_END
from src.data.instruct_sft import build_chat_sft_records, build_instruct_sft
from src.data.sft_sources import handauthored_records
from src.data.sft_loader import SFTLoader
from src.data.tokenize import ByteTokenizer


def test_build_chat_sft_records_masks_only_assistant():
    tok = ByteTokenizer()
    rows = [{"messages": [{"role": "user", "content": "ping"},
                          {"role": "assistant", "content": "pong"}]}]
    recs = list(build_chat_sft_records(rows, tok))
    assert len(recs) == 1
    rec = recs[0]
    assert len(rec["input_ids"]) == len(rec["target_ids"]) == len(rec["loss_mask"])
    # The trained targets decode to exactly the assistant content + <|im_end|> (no extra EOS).
    trained = [rec["target_ids"][j] for j in range(len(rec["loss_mask"])) if rec["loss_mask"][j]]
    # Includes the trailing <|im_end|> (the chat EOS) so the model learns to stop, and no extra EOS.
    assert tok.decode(trained) == f"pong{IM_END}"


def test_over_length_examples_dropped():
    tok = ByteTokenizer()
    rows = [{"messages": [{"role": "user", "content": "x"},
                          {"role": "assistant", "content": "y" * 500}]}]
    assert list(build_chat_sft_records(rows, tok, max_seq_len=50)) == []


def test_build_instruct_sft_end_to_end(tmp_path):
    manifest = build_instruct_sft(handauthored_records(), tmp_path,
                                  tokenizer="qwen25", byte_fallback=True, seq_len=8192)

    # Two-artifact layout under shared/sft/.
    cleaned = tmp_path / "sft" / "cleaned" / "instruct" / "records.jsonl"
    tok_dir = tmp_path / "sft" / "tokenized" / "qwen25-8k"
    assert cleaned.exists()
    assert (tok_dir / "instruct.jsonl").exists() and (tok_dir / "manifest.json").exists()

    # Cleaned rows are tokenizer-agnostic {messages, source, license}.
    first = json.loads(cleaned.read_text().splitlines()[0])
    assert "messages" in first and "source" in first and "license" in first

    # Manifest records the documented fields incl. the chat-EOS convention.
    assert manifest["template"] == "qwen-chatml"
    assert manifest["chat_eos"] == IM_END
    assert manifest["tokenizer"] == "qwen25"
    assert manifest["n_records"] == len(list(handauthored_records()))
    assert manifest["n_tokens"] > 0
    assert manifest["sources"].get("handauthored") == manifest["n_records"]

    # Tokenized records drop straight into the M9 SFTLoader (same shape).
    loader = SFTLoader(tok_dir / "instruct.jsonl", seq_len=8192, batch_size=2)
    inputs, targets, mask = next(loader.epoch())
    assert inputs.shape == targets.shape == mask.shape
    assert mask.sum() > 0


def test_build_chat_sft_records_with_system_prompt():
    tok = ByteTokenizer()
    rows = [{
        "messages": [
            {"role": "system", "content": "You are a code completion engine."},
            {"role": "user", "content": "function add(a: number, b: number): number {"},
            {"role": "assistant", "content": "return a + b; }"}
        ]
    }]
    recs = list(build_chat_sft_records(rows, tok))
    assert len(recs) == 1
    rec = recs[0]
    trained = [rec["target_ids"][j] for j in range(len(rec["loss_mask"])) if rec["loss_mask"][j]]
    untrained = [rec["target_ids"][j] for j in range(len(rec["loss_mask"])) if not rec["loss_mask"][j]]
    
    trained_str = tok.decode(trained)
    untrained_str = tok.decode(untrained)
    
    # Assistant content + <|im_end|> are trained
    assert "return a + b; }" in trained_str
    assert trained_str.endswith(IM_END)
    
    # System prompt, user prompt, and assistant header are in untrained (loss_mask == 0)
    assert "code completion engine" in untrained_str
    assert "function add" in untrained_str
    assert "code completion engine" not in trained_str
    assert "function add" not in trained_str


def test_build_instruct_sft_with_code_records(tmp_path):
    from src.data.sft_sources import code_records
    manifest = build_instruct_sft(code_records(), tmp_path,
                                  tokenizer="qwen25", byte_fallback=True, seq_len=4096)
    assert manifest["template"] == "qwen-chatml"
    assert manifest["chat_eos"] == IM_END
    assert manifest["n_records"] == len(list(code_records()))
    assert manifest["sources"].get("code") == manifest["n_records"]

    tok_dir = tmp_path / "sft" / "tokenized" / "qwen25-4k"
    assert (tok_dir / "instruct.jsonl").exists()


def test_m12_49152_tokenizer_wired_across_sft_drivers(tmp_path):
    import json
    from pathlib import Path
    from src.data.reasoning_sft import build_reasoning_sft
    from src.data.tool_sft import build_tool_sft
    from src.data.tokenize import M12_VOCAB_SIZE, load_m12_tokenizer

    vocab_file = tmp_path / "vocab-49152.json"
    vocab_file.write_text(json.dumps({
        "vocab": {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
    }))
    tok = load_m12_tokenizer(str(vocab_file))
    assert tok.vocab_size == M12_VOCAB_SIZE == 49152
    assert len(tok) == 49152

    instruct_rows = [{
        "messages": [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "Hi!"}],
        "source": "handauthored",
        "license": "mit",
    }]
    m_inst = build_instruct_sft(instruct_rows, tmp_path / "inst",
                                model_id=str(vocab_file), seq_len=128)
    assert m_inst["tokenizer"] == "m12"
    assert m_inst["vocab_size"] == 49152
    assert m_inst["token_dtype"] == "uint16"
    assert m_inst["licenses"] == {"handauthored": "mit"}
    assert m_inst["zero_canary_overlap"] is True
    assert m_inst["n_records"] == 1

    reasoning_rows = [{
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "<think>2+2=4</think>\n4"},
        ],
        "source": "handauthored",
        "license": "mit",
    }]
    m_reas = build_reasoning_sft(reasoning_rows, tmp_path / "reas", tokenizer="m12",
                                 model_id=str(vocab_file), seq_len=128)
    assert m_reas["tokenizer"] == "m12"
    assert m_reas["n_masked_records"] == 1
    packed_m = json.loads((Path(m_reas["packed_dir"]) / "manifest.json").read_text())
    assert packed_m["dtype"] == "uint16"

    tool_rows = [{
        "messages": [
            {"role": "system", "content": 'Tools:\n<tools>\n[{"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}}]\n</tools>'},
            {"role": "user", "content": "Add 1"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "add", "arguments": {"a": 1}}\n</tool_call>'},
        ],
        "source": "handauthored",
        "license": "mit",
    }]
    m_tool = build_tool_sft(tool_rows, tmp_path / "tool", tokenizer="m12",
                            model_id=str(vocab_file), seq_len=256)
    assert m_tool["tokenizer"] == "m12"
    assert m_tool["n_records"] == 1


def test_build_chat_sft_records_rejects_out_of_range_and_negative_ids():
    import pytest

    class _BadTok:
        vocab_size = 100

        def __init__(self, bad_id: int):
            self.bad_id = bad_id

        def encode(self, text: str) -> list[int]:
            return [1, self.bad_id]

    rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}]
    with pytest.raises(ValueError, match=">= tokenizer vocab_size"):
        list(build_chat_sft_records(rows, _BadTok(100)))
    with pytest.raises(ValueError, match="negative token id"):
        list(build_chat_sft_records(rows, _BadTok(-1)))
