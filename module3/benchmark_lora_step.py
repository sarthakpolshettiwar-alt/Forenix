"""
module3/benchmark_lora_step.py

Benchmarks Candidate C2 training step speed on RTX 3050.
- Model: CLIP ViT-B/16 vision tower + LoRA rank 8 on q_proj/v_proj of layers [0, 1, 8, 9, 10, 11].
- Precision: fp16 autocast.
- Batch size: 16, grad accum: 4.
- Measures seconds per step and projects epoch duration.
"""

import time
import torch
import torch.nn as nn
from transformers import CLIPVisionModel
import peft

def main():
    print("=" * 70)
    print("C2 BENCHMARK: MEASURING SECONDS PER STEP & PROJECTED EPOCH TIME")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})")

    t0 = time.time()
    base_model = CLIPVisionModel.from_pretrained(
        "openai/clip-vit-base-patch16",
        local_files_only=True
    ).to(device)

    lora_config = peft.LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=[0, 1, 8, 9, 10, 11],
        lora_dropout=0.05,
        bias="none"
    )
    lora_vision = peft.get_peft_model(base_model, lora_config)

    class CLIPClassifier(nn.Module):
        def __init__(self, vision_model):
            super().__init__()
            self.vision = vision_model
            self.classifier = nn.Linear(768, 1)

        def forward(self, pixel_values):
            outputs = self.vision(pixel_values=pixel_values)
            # pooler_output or last_hidden_state[:, 0, :]
            cls_token = outputs.last_hidden_state[:, 0, :]
            logits = self.classifier(cls_token)
            return logits

    model = CLIPClassifier(lora_vision).to(device)
    print(f"Model initialized in {time.time()-t0:.2f}s")
    lora_vision.print_trainable_parameters()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    # Warmup
    dummy_x = torch.randn(16, 3, 224, 224, device=device)
    dummy_y = torch.randint(0, 2, (16, 1), device=device, dtype=torch.float32)

    print("\nWarming up CUDA...")
    for _ in range(3):
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(dummy_x)
            loss = criterion(out, dummy_y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()

    # Benchmark: 20 micro-batches of batch 16 (5 optimizer steps of accum 4)
    n_micro_batches = 20
    grad_accum = 4
    n_optimizer_steps = n_micro_batches // grad_accum

    print(f"Benchmarking {n_micro_batches} micro-batches (batch=16, accum={grad_accum} -> {n_optimizer_steps} optimizer steps)...")
    torch.cuda.synchronize()
    t_bench_start = time.time()

    optimizer.zero_grad()
    for b in range(n_micro_batches):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(dummy_x)
            loss = criterion(out, dummy_y) / grad_accum
        scaler.scale(loss).backward()

        if (b + 1) % grad_accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

    torch.cuda.synchronize()
    total_time = time.time() - t_bench_start

    sec_per_microbatch = total_time / n_micro_batches
    sec_per_step = total_time / n_optimizer_steps
    images_per_sec = (16 * n_micro_batches) / total_time

    # Training set size: 25,905 clean images (or 51,810 with precomputed augs)
    n_train_samples = 25905
    steps_per_epoch = n_train_samples / 16
    projected_epoch_sec = steps_per_epoch * sec_per_microbatch

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS:")
    print(f"  Time for {n_micro_batches} batches: {total_time:.3f} s")
    print(f"  Throughput:                 {images_per_sec:.1f} images/s")
    print(f"  Seconds per micro-batch (16): {sec_per_microbatch:.4f} s")
    print(f"  Seconds per step (accum 4, 64): {sec_per_step:.4f} s")
    print(f"  Dataset size:               {n_train_samples} samples/epoch")
    print(f"  Projected time per epoch:   {projected_epoch_sec:.1f} s ({projected_epoch_sec/60:.2f} min)")
    print(f"  Projected 5 epochs time:    {projected_epoch_sec*5/60:.2f} min")
    print("=" * 70)

if __name__ == "__main__":
    main()

