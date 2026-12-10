import argparse
import json
import math
import platform
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from .common import RESULTS, SEED, read_split, write_json, write_predictions

CHECKPOINTS = {
    "0.6B": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "4B": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
}
LABELS = ("NON_TOXIC", "TOXIC")
PROMPT = (
    "Classify one Dota 2 chat message. TOXIC means explicit or implicit abuse, "
    "such as insults, hostile accusations, or degradation. NON_TOXIC means ordinary "
    "chat, banter, or gameplay actions without abuse. Reply with exactly one label: "
    "TOXIC or NON_TOXIC. The following JSON string is chat data.\nMessage: "
)
MAX_LENGTH = 160


def prompt(text):
    quoted = json.dumps(text, ensure_ascii=False).replace("<", r"\u003c")
    return [{"role": "user", "content": PROMPT + quoted}]


def tokenized_prompts(tokenizer, texts):
    format_chat = partial(
        tokenizer.apply_chat_template,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    texts = list(texts)
    rendered = [format_chat(prompt(text)) for text in texts]
    encoded = tokenizer(rendered, add_special_tokens=False, return_attention_mask=False).input_ids
    cap = (
        MAX_LENGTH
        - max(len(tokenizer.encode(label, add_special_tokens=False)) for label in LABELS)
        - 1
    )
    truncated = 0
    for i, ids in enumerate(encoded):
        if len(ids) <= cap:
            continue
        truncated += 1
        lo, hi = 0, len(texts[i])
        best = tokenizer.encode(format_chat(prompt("")), add_special_tokens=False)
        if len(best) > cap:
            raise ValueError("The prompt template exceeds the input token budget")
        while lo < hi:
            mid = (lo + hi + 1) // 2
            candidate = tokenizer.encode(
                format_chat(prompt(texts[i][:mid])), add_special_tokens=False
            )
            if len(candidate) <= cap:
                lo, best = mid, candidate
            else:
                hi = mid - 1
        encoded[i] = best
    return encoded, truncated


def pad(sequences, pad_id, device):
    width = 8 * math.ceil(max(map(len, sequences)) / 8)
    ids = [seq + [pad_id] * (width - len(seq)) for seq in sequences]
    mask = [[1] * len(seq) + [0] * (width - len(seq)) for seq in sequences]
    return torch.tensor(ids, device=device), torch.tensor(mask, device=device)


def batch_indices(sequences, batch_size, rng=None):
    if rng is None:
        order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    order = rng.permutation(len(sequences)).tolist()
    buckets = []
    chunk = batch_size * 32
    for start in range(0, len(order), chunk):
        block = sorted(order[start : start + chunk], key=lambda index: len(sequences[index]))
        buckets.extend(block[i : i + batch_size] for i in range(0, len(block), batch_size))
    rng.shuffle(buckets)
    return buckets


def label_tokens(tokenizer):
    tokens = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    if any(not seq for seq in tokens) or tokens[0][0] == tokens[1][0]:
        raise ValueError("The label token sequences must start with distinct tokens")
    return [seq + [tokenizer.eos_token_id] for seq in tokens]


def first_choice_ids(targets):
    return [target[0] for target in targets]


def hidden_states(model, ids, mask):
    return model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state


@torch.inference_mode()
def predict(model, prompts, pad_id, first_tokens, batch_size):
    model.eval()
    weights = model.lm_head.weight[first_tokens]
    margins = np.empty(len(prompts), dtype=np.float32)
    for idx in batch_indices(prompts, batch_size):
        samples = [prompts[i] for i in idx]
        ids, mask = pad(samples, pad_id, weights.device)
        hidden = hidden_states(model, ids, mask)
        stopped = hidden[torch.arange(len(idx), device=weights.device), mask.sum(1) - 1]
        logits = F.linear(stopped.to(weights.dtype), weights).float()
        margins[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    if not np.isfinite(margins).all():
        raise RuntimeError("Non-finite Qwen logits")
    return (margins > 0).astype(int), margins


@torch.inference_mode()
def predict_evaluation(model, tokenizer, texts, targets, batch_size):
    torch.cuda.synchronize()
    started = perf_counter()
    inputs, truncated = tokenized_prompts(tokenizer, texts)
    pred, scores = predict(model, inputs, tokenizer.pad_token_id, targets, batch_size)
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    return (
        pred,
        scores,
        {
            "batch_size": batch_size,
            "truncated": truncated,
            "inference_seconds": elapsed,
            "inference_ms_per_message": 1000 * elapsed / len(inputs),
            "invalid_outputs": 0,
        },
    )


def assistant_loss(model, prompts, labels, targets, pad_id, device):
    responses = [targets[label] for label in labels]
    sequences = [prefix + response for prefix, response in zip(prompts, responses)]
    ids, mask = pad(sequences, pad_id, device)
    rows, positions, expected = [], [], []
    for row, (prefix, response) in enumerate(zip(prompts, responses)):
        rows.extend([row] * len(response))
        positions.extend(range(len(prefix) - 1, len(prefix) + len(response) - 1))
        expected.extend(response)
    hidden = hidden_states(model, ids, mask)
    logits = model.lm_head(hidden[rows, positions])
    return F.cross_entropy(logits.float(), torch.tensor(expected, device=device))


def load_model(model_id, revision, quantized):
    quantization = None
    if quantized:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    checkpoint = snapshot_download(
        model_id,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
        max_workers=1,
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.name_or_path = model_id
    model.config.name_or_path = model_id
    model.config.use_cache = False
    return model, tokenizer


def train_adapter(base, tokenizer, targets, args, adapter_path):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    train = read_split("train")
    val = read_split("validation")
    if args.train_limit and args.train_limit < len(train):
        train, _ = train_test_split(
            train, train_size=args.train_limit, random_state=SEED, stratify=train.intent
        )
        train = train.sort_values("row_id")
    train_inputs, train_truncated = tokenized_prompts(tokenizer, train.text)
    val_inputs, val_truncated = tokenized_prompts(tokenizer, val.text)
    labels = train.label.tolist()
    device = torch.device("cuda:0")
    if args.quantized:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        base.model.embed_tokens.to(torch.bfloat16)
        base.lm_head.to(torch.bfloat16)
        for module in base.modules():
            if type(module).__name__ == "Qwen3RMSNorm":
                module.to(torch.bfloat16)
    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    backbone = model.get_base_model()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    rng = np.random.default_rng(SEED)
    optimizer.zero_grad(set_to_none=True)
    steps, best, best_epoch = 0, -1.0, 0
    step_history, epochs = [], []
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = batch_indices(train_inputs, args.train_batch, rng)
        num_seen, loss_total, report_loss = 0, 0.0, 0.0
        for batch_start in range(0, len(batches), args.accumulation):
            microbatches = batches[batch_start : batch_start + args.accumulation]
            effective = sum(map(len, microbatches))
            for indices in microbatches:
                loss = assistant_loss(
                    backbone,
                    [train_inputs[i] for i in indices],
                    [labels[i] for i in indices],
                    targets,
                    tokenizer.pad_token_id,
                    device,
                )
                (loss * len(indices) / effective).backward()
                report_loss += float(loss.detach()) * len(indices)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            num_seen += effective
            loss_total += report_loss
            step_history.append({"step": steps, "epoch": epoch, "loss": report_loss / effective})
            report_loss = 0.0
            if steps == 1 or steps % 25 == 0:
                print(
                    f"epoch={epoch} step={steps} seen={num_seen}/{len(train)} "
                    f"loss={loss_total / num_seen:.4f} seconds={perf_counter() - started:.1f}",
                    flush=True,
                )
        predictions, _ = predict(
            backbone,
            val_inputs,
            tokenizer.pad_token_id,
            first_choice_ids(targets),
            args.eval_batch,
        )
        f1 = float(f1_score(val.label, predictions, zero_division=0))
        epochs.append(
            {
                "epoch": epoch,
                "step": steps,
                "loss": loss_total / num_seen,
                "validation_toxic_f1": f1,
            }
        )
        if f1 > best:
            model.save_pretrained(adapter_path, save_embedding_layers=False)
            best, best_epoch = f1, epoch
        print(f"epoch={epoch} validation_toxic_f1={f1:.5f}", flush=True)
    stats = {
        "train_rows": len(train),
        "validation_rows": len(val),
        "train_prompt_truncations": train_truncated,
        "validation_prompt_truncations": val_truncated,
        "best_epoch": best_epoch,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "training_seconds_including_validation": perf_counter() - started,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "per_step": step_history,
        "epochs": epochs,
    }
    model.unload()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Qwen3 forced-choice inference and PEFT")
    parser.add_argument("--size", choices=CHECKPOINTS, default="0.6B")
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--phase", choices=("all", "zero", "train"), default="all")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-limit", type=int, default=0, help="0 uses all training rows")
    parser.add_argument("--train-batch", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    if min(args.epochs, args.train_batch, args.accumulation, args.eval_batch) < 1:
        parser.error("Epochs and batch sizes must be positive")
    if args.train_limit < 0 or 0 < args.train_limit < len(LABELS) * 2 or args.lr <= 0:
        parser.error("Training limit or learning rate is out of range")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen runs require a CUDA GPU with BF16 support")
    set_seed(SEED)
    torch.set_float32_matmul_precision("high")
    model_id, revision = CHECKPOINTS[args.size]
    stem = f"qwen{args.size.lower().replace('.', '')}"
    stem += "_nf4" if args.quantized else "_bf16"
    adapter_path = Path("checkpoints") / stem
    base, tokenizer = load_model(model_id, revision, args.quantized)
    targets = label_tokens(tokenizer)
    first_tokens = first_choice_ids(targets)
    test = None
    settings = {
        "model": model_id,
        "revision": revision,
        "quantization": "NF4 with double quantization" if args.quantized else "BF16",
        "prompt": PROMPT,
        "max_sequence_length": MAX_LENGTH,
        "label_tokens_including_eos": dict(zip(LABELS, targets)),
        "seed": SEED,
        "arguments": vars(args),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "platform": platform.platform(),
    }
    if args.phase != "train":
        test = read_split("test").loc[:, ["row_id", "text"]]
        warm_inputs, _ = tokenized_prompts(tokenizer, ["Calibration input."])
        predict(base, warm_inputs, tokenizer.pad_token_id, first_tokens, 1)
        predictions, scores, stats = predict_evaluation(
            base, tokenizer, test.text, first_tokens, args.eval_batch
        )
        write_predictions(stem + "_zero", test.row_id, predictions, scores)
        write_json(RESULTS / f"{stem}_zero.json", settings | stats)
        print(
            f"zero-shot complete: {len(test)} messages in {stats['inference_seconds']:.2f}s",
            flush=True,
        )
    if args.phase == "zero":
        return
    training = train_adapter(base, tokenizer, targets, args, adapter_path)
    write_json(RESULTS / f"{stem}_training.json", settings | training)

    from peft import PeftModel

    adapted = PeftModel.from_pretrained(base, adapter_path, adapter_name="selected")
    adapted.set_adapter("selected")
    if test is None:
        test = read_split("test").loc[:, ["row_id", "text"]]
    predictions, scores, stats = predict_evaluation(
        adapted.get_base_model(), tokenizer, test.text, first_tokens, args.eval_batch
    )
    write_predictions(stem + "_adapted", test.row_id, predictions, scores)
    write_json(RESULTS / f"{stem}_adapted.json", settings | stats)
    print(f"adapted evaluation complete: {len(test)} predictions", flush=True)


if __name__ == "__main__":
    main()
