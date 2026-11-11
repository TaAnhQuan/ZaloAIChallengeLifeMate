"""Fine-tune PhoWhisper on the manifests from prepare_data.py and save a plain model folder.

Default is LoRA (adapter merged back into the model). Options added after run 1 (small, LoRA r32, 3 epochs, validation
WER 14.03%) and NOT yet measured: --full (all weights, lower learning rate), --augment (speed and noise on the training
audio), --spec-augment (masking inside the model), --add-holdout (final model on train + hold-out).
Needs peft and accelerate in the environment (plans/asr/ASR_FINETUNE_GUIDE.md).
Run from the repo root:
  python training_code/asr_finetune/train_lora.py --output-dir .runtime/asr-finetune/run1
Result: <output-dir>/merged  (fp16 model folder loadable by codes.zaic_asr.ASR(model_id=<folder>))
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,  # noqa: E402
                          WhisperProcessor, set_seed)

from codes.zaic_asr.audio import load_audio  # noqa: E402
from codes.zaic_asr.config import MODEL_ID, REVISION  # noqa: E402


def snapshot_dir(model_id, revision):
    hf_home = Path(os.environ.get("HF_HOME") or ROOT / ".runtime/huggingface")
    return hf_home / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision


def augment_audio(audio, rng):
    """Random speed change (0.9 / 1.0 / 1.1; pitch moves with it) and, one time in three, white noise at 15-30 dB SNR."""
    audio = np.asarray(audio, dtype=np.float32)
    factor = rng.choice([0.9, 1.0, 1.1])
    if factor != 1.0 and len(audio) > 1:
        new_len = max(2, int(len(audio) / factor))
        audio = np.interp(np.linspace(0, len(audio) - 1, new_len), np.arange(len(audio)), audio).astype(np.float32)
    if rng.random() < 1 / 3:
        power = float(np.mean(audio ** 2)) + 1e-10
        snr_db = rng.uniform(15, 30)
        audio = audio + rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), len(audio)).astype(np.float32)
    return audio


class Clips(torch.utils.data.Dataset):
    def __init__(self, manifests, processor, augment=False):
        if isinstance(manifests, (str, Path)):
            manifests = [manifests]
        self.rows = [json.loads(line) for m in manifests
                     for line in Path(m).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.processor, self.augment = processor, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio = load_audio(row["audio"])
        if self.augment:                                  # a fresh random draw every time a clip is read
            audio = augment_audio(audio, np.random.default_rng())
        features = self.processor.feature_extractor(audio, sampling_rate=16000, return_tensors="np").input_features[0]
        return {"input_features": features, "labels": self.processor.tokenizer(row["text"]).input_ids}


class Collator:
    def __init__(self, processor, decoder_start_token_id):
        self.processor, self.start = processor, decoder_start_token_id

    def __call__(self, items):
        batch = self.processor.feature_extractor.pad([{"input_features": i["input_features"]} for i in items],
                                                     return_tensors="pt")
        labels = self.processor.tokenizer.pad([{"input_ids": i["labels"]} for i in items], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.start).all():          # the model prepends the start token itself
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID, help="hub id of the base model (default: codes/zaic_asr/config.py)")
    parser.add_argument("--revision", default=REVISION, help="pinned revision of --model-id")
    parser.add_argument("--base", type=Path, default=None, help="local model folder; default: the cached snapshot of --model-id")
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".runtime/asr-finetune/data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=None, help="default 3e-4 for LoRA, 1e-5 with --full")
    parser.add_argument("--full", action="store_true", help="train all weights instead of a LoRA adapter (small model only on 12 GB)")
    parser.add_argument("--augment", action="store_true", help="speed (0.9-1.1x) and noise augmentation of the training audio")
    parser.add_argument("--spec-augment", action="store_true", help="Whisper SpecAugment: random time and frequency masks")
    parser.add_argument("--add-holdout", action="store_true",
                        help="also train on the hold-out clips (final model; no early stopping, hold-out loss no longer meaningful)")
    parser.add_argument("--batch-size", type=int, default=4, help="per step; lower it if the GPU runs out of memory")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke tests); -1 trains for --epochs")
    args = parser.parse_args()
    args.base = args.base or snapshot_dir(args.model_id, args.revision)
    if args.output_dir.exists():
        parser.error("choose a new --output-dir")
    if not args.base.is_dir():
        parser.error(f"base model folder not found: {args.base}")
    if args.lr is None:
        args.lr = 1e-5 if args.full else 3e-4
    set_seed(args.seed)
    processor = WhisperProcessor.from_pretrained(args.base)
    processor.tokenizer.set_prefix_tokens(language="vietnamese", task="transcribe")
    extra = dict(apply_spec_augment=True, mask_time_prob=0.05, mask_time_length=10,
                 mask_feature_prob=0.05, mask_feature_length=10) if args.spec_augment else {}
    model = WhisperForConditionalGeneration.from_pretrained(args.base, **extra)   # fp32 weights; fp16 autocast below
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    if not args.full:
        model.model.encoder.conv1.register_forward_hook(lambda module, inputs, output: output.requires_grad_(True))
        lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable:,}")
    train_files = [args.data_dir / "train.jsonl"] + ([args.data_dir / "holdout.jsonl"] if args.add_holdout else [])
    train_set = Clips(train_files, processor, augment=args.augment)
    hold_set = Clips(args.data_dir / "holdout.jsonl", processor)
    evaluate = "no" if args.add_holdout else "epoch"
    training = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_steps=100, num_train_epochs=args.epochs, max_steps=args.max_steps, lr_scheduler_type="linear",
        fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy=evaluate, save_strategy=evaluate, save_total_limit=2, load_best_model_at_end=not args.add_holdout,
        metric_for_best_model="eval_loss", greater_is_better=False, logging_steps=25, seed=args.seed,
        remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=args.workers, report_to=[])
    trainer = Seq2SeqTrainer(model=model, args=training, train_dataset=train_set, eval_dataset=hold_set,
                             data_collator=Collator(processor, model.config.decoder_start_token_id))
    trainer.train()
    merged = (trainer.model if args.full else trainer.model.merge_and_unload()).to(torch.float16)
    merged.generation_config.language = "vi"
    merged.generation_config.task = "transcribe"
    out = args.output_dir / "merged"
    merged.save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    (args.output_dir / "run.json").write_text(json.dumps({
        "base": str(args.base), "base_model": args.model_id, "base_revision": args.revision, "seed": args.seed, "epochs": args.epochs,
        "lr": args.lr, "rank": None if args.full else args.rank, "full_finetune": args.full, "augment": args.augment,
        "spec_augment": args.spec_augment, "add_holdout": args.add_holdout, "trainable_parameters": trainable,
        "effective_batch": args.batch_size * args.grad_accum,
        "train_clips": len(train_set), "holdout_clips": len(hold_set),
        "log_history": trainer.state.log_history}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Merged model saved to {out}")


if __name__ == "__main__":
    main()
