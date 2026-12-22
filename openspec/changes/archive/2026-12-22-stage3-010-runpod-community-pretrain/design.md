# Design

## Context

Gorgon `0.1.0` Stage 3 (`#573`) pretrains the `1.14B` active / `5.11B` total paired `[Mamba-2 + MoE]` model (`config/gorgon-0.1.0.yaml`) over a `30B`-token 3-stage WSD curriculum (`stage1-8k` `23.4B` -> `stage2-32k` `3.6B` -> `0.1.0-stable-27B` snapshot -> `stage3-64k` `3.0B` linear anneal). Live RunPod GraphQL inspection confirmed `0` GPUs with spot pricing (`communitySpotPrice=null`, `secureSpotPrice=null`), leaving RunPod **Community Cloud** (`$2.69/GPU/hr`, `$21.52/hr` for `8x H100 SXM`) as the cost-optimal RunPod tier.

## Decisions

1. **Read-only `RunPodClient.get_gpu_prices` & `cloud_pod.py prices`:** Query `gpuTypes` via existing `RunPodClient.execute_graphql()` (respecting injected `transport` for hermetic unit tests), sort ascending by `communityPrice or securePrice`, and emit Community/hr, Secure/hr, and `8x` Community/hr columns plus a clear note when `0` GPUs expose spot pricing.
2. **RunPod-pinned SkyPilot recipes use `use_spot: false`:** Keep `job_recovery: { strategy: FAILOVER }` and stateless R2 resume intact, set `use_spot: false` when `cloud: runpod` so `sky launch --dryrun -y` resolves against RunPod's live catalog, and document `--use-spot --cloud any` for multi-cloud spot pools.
3. **`MVPPretrainPlan.cloud_type` forwarding:** Add optional `cloud_type: str | None = None` (`ALL`, `COMMUNITY`, `SECURE`) to `MVPPretrainPlan`, validate it in `validate_plan()`, forward `--cloud-type <val>` in `build_cloud_pod_command()`, and expose `--cloud-type` on `scripts/mvp_pretrain.py` (`plan` and `decay-plan`).
4. **Local MLX POC sanity gate before cloud spend (`#573` Task 1):** Run `scripts/smoke_test.py --data data/split` (M4 resume exactness + eval) and verify local MLX dense->MoE training step health prior to provisioning RunPod `8x H100` Community Cloud.

## Risks / Trade-offs

- **Pre-baked GHCR image not yet published:** `ghcr.io/travisgalloway/gorgon-cuda:0.1.0` returns HTTP 404 on GHCR; live RunPod Community Cloud launch must use `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (standard template default) until the Docker image is built and pushed to GHCR.
- **Stage-scoped R2 shard manifests:** R2 manifests live at `s3://gorgon-training/data/shards/{stage1-8k,stage2-32k,stage3-64k}/manifest.json`, so Stage 1 launches target `s3://gorgon-training/data/shards/stage1-8k/`.
