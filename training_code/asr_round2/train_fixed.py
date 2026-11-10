"""Fixed-recipe LoRA training with NO evaluation set (cross-fit folds, optional final retrain). Resumable.

Recipe = small-run1: LoRA r32 / alpha 64 / dropout 0.05 on q,k,v,out,fc1,fc2; lr 5e-4 linear, 100 warmup steps; 3 fixed
epochs; per-device batch 8 x accumulation 2; fp16 autocast; gradient checkpointing; seed 0. The epoch count is fixed
(run 1 picked its last epoch with the hold-out; the hold-out is never used here).
Every run: split guard first (fail loudly), run_meta.json, a checkpoint every epoch, merged fp16 model + model_manifest.json.
  python -m training_code.asr_round2.train_fixed --train-manifest fold0_train.jsonl --output-dir <new> [--check-heldout fold0_heldout.jsonl --dev-fold 0]
  --resume continues an interrupted run in the same output folder.  --allow-holdout is for the final retrain only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,  # noqa: E402
                          WhisperProcessor, set_seed)

from codes.agent.asr_model_manifest import MANIFEST_NAME, build_manifest, verify_model_dir  # noqa: E402
from training_code.asr_finetune.train_lora import Clips, Collator, snapshot_dir  # noqa: E402
from training_code.asr_round2.common import (_version, last_checkpoint, read_jsonl, sha256_file, write_json, write_run_meta)  # noqa: E402
from training_code.asr_round2.split_guard import SplitGuard  # noqa: E402

BASE = ("vinai/PhoWhisper-small", "a86b604c346caf7148c37512eafe783a16420adb")


class AugmentedClips(Clips):
    """Clips with random waveform augmentation (speed, reverb, noise), a fresh draw each time a clip is read."""

    def __getitem__(self, index):
        import numpy as np
        from codes.zaic_asr.audio import load_audio
        from training_code.asr_round2.augment import augment_waveform
        row = self.rows[index]
        audio = augment_waveform(load_audio(row["audio"]), np.random.default_rng())
        features = self.processor.feature_extractor(audio, sampling_rate=16000, return_tensors="np").input_features[0]
        return {"input_features": features, "labels": self.processor.tokenizer(row["text"]).input_ids}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--waveform-augment", action="store_true", help="Phase F1: speed/reverb/noise augmentation of the training audio")
    parser.add_argument("--spec-augment", action="store_true", help="light SpecAugment masks inside the model")
    parser.add_argument("--train-manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-heldout", type=Path, default=None, help="manifest of the fold this model must not see (guard only)")
    parser.add_argument("--dev-fold", type=int, default=None)
    parser.add_argument("--allow-holdout", action="store_true")
    parser.add_argument("--model-id", default=BASE[0])
    parser.add_argument("--revision", default=BASE[1])
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1, help="smoke tests only")
    parser.add_argument("--deterministic", action="store_true", help="torch deterministic algorithms (warn only)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()

    rows = [r for m in args.train_manifest for r in read_jsonl(m)]
    guard = SplitGuard()
    guard.assert_clean(rows, allow_holdout=args.allow_holdout)               # fails loudly on any overlap
    if args.check_heldout:
        held = read_jsonl(args.check_heldout)
        guard.assert_clean(held)
        errors = guard.check_folds(rows + held, args.dev_fold if args.dev_fold is not None else held[0]["fold"])
        if errors:
            raise SystemExit(f"FOLD GUARD FAILED: {errors}")
    print(f"Split guard OK: {len(rows)} clips, {len({r['id'] for r in rows})} samples", flush=True)

    out = args.output_dir
    if out.exists() and not args.resume:
        parser.error(f"{out} exists; choose a new folder or pass --resume")
    out.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    set_seed(args.seed)
    base = snapshot_dir(args.model_id, args.revision)
    if not base.is_dir():
        raise SystemExit(f"base model not found: {base}")
    processor = WhisperProcessor.from_pretrained(base)
    processor.tokenizer.set_prefix_tokens(language="vietnamese", task="transcribe")
    extra = dict(apply_spec_augment=True, mask_time_prob=0.05, mask_time_length=10, mask_feature_prob=0.05,
                 mask_feature_length=10) if args.spec_augment else {}
    model = WhisperForConditionalGeneration.from_pretrained(base, **extra)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.model.encoder.conv1.register_forward_hook(lambda module, inputs, output: output.requires_grad_(True))
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    train_set = (AugmentedClips if args.waveform_augment else Clips)(args.train_manifest, processor)
    config = {k: (str(v) if isinstance(v, Path) else [str(p) for p in v] if isinstance(v, list) else v)
              for k, v in vars(args).items()}
    config["train_manifest_sha256"] = [sha256_file(m) for m in args.train_manifest]
    write_json(out / "run_config.json", config)
    training = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, warmup_steps=100,
        num_train_epochs=args.epochs, max_steps=args.max_steps, lr_scheduler_type="linear", fp16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no", save_strategy="epoch", save_total_limit=2, logging_steps=25, seed=args.seed,
        data_seed=args.seed, remove_unused_columns=False, label_names=["labels"],
        dataloader_num_workers=args.workers, report_to=[])
    trainer = Seq2SeqTrainer(model=model, args=training, train_dataset=train_set,
                             data_collator=Collator(processor, model.config.decoder_start_token_id))
    trainer.train(resume_from_checkpoint=last_checkpoint(out / "checkpoints") if args.resume else None)

    merged = trainer.model.merge_and_unload().to(torch.float16)
    merged.generation_config.language = "vi"
    merged.generation_config.task = "transcribe"
    target = out / "merged"
    merged.save_pretrained(target, safe_serialization=True)
    processor.save_pretrained(target)
    run_json = out / "run.json"
    write_json(run_json, {"base_model": args.model_id, "base_revision": args.revision, "seed": args.seed,
                          "epochs": args.epochs, "lr": args.lr, "rank": args.rank,
                          "effective_batch": args.batch_size * args.grad_accum, "train_clips": len(train_set),
                          "allow_holdout": args.allow_holdout, "log_history": trainer.state.log_history})
    manifest = build_manifest(target, base_model=args.model_id, base_revision=args.revision, run_json=run_json,
                              recipe={k: config[k] for k in ("epochs", "lr", "rank", "batch_size", "grad_accum", "seed")},
                              seeds={"training": args.seed},
                              versions={n: _version(n) for n in ("torch", "transformers", "peft", "accelerate", "numpy")})
    write_json(target / MANIFEST_NAME, manifest)
    verified = verify_model_dir(target)
    write_run_meta(out / "run_meta.json", config, seed=args.seed, started=started,
                   extra={"parameter_count": verified["parameter_count"], "manifest_sha256": verified["manifest_sha256"]})
    print(f"Merged model saved to {target} ({verified['parameter_count']:,} parameters)", flush=True)


if __name__ == "__main__":
    main()
