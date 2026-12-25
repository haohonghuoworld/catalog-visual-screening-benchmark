# Haohonghuo World | CPU catalog image screening pilot

Internal technical supplement. Photo usage rights require confirmation before external sharing. This report contains no source photos.

We completed an initial CPU experiment using images mapped to the Catfield and Dogfield iOS catalog snapshots. The goal was to test whether simple image fingerprints can flag transformed copies for human review. The experiment creates exact-copy, JPEG, resized and center-cropped examples. Distinct catalog product IDs provide weak negative examples. These labels were generated automatically and have not been validated by a merchandiser.

Run 20261224T010151Z. Source images 30 across 10 product IDs. Development pairs 135, held-out pairs 135. Product groups are split before transformations.

| Method | Distance threshold | Held-out detected duplicates | Held-out weak-negative alarms |
|---|---|---|---|
| sha256 | 0 | 15 / 60 | 0 / 75 |
| dhash | 23 | 60 / 60 | 8 / 75 |

Per-image in-memory decoding and extraction p95 47.939 ms across 150 measurements on AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD. This combines SHA-256 and difference hashing and does not measure cloud request latency.

The hash baseline gives us an inspectable starting point. Cropping failures and weak-negative alarms are candidates for further review. We do not claim that the current data proves reliable SKU or variant recognition. A human must approve catalog changes.

Our next step is to verify photo rights, annotate confusing colors and sizes, and reserve a product-family holdout. We would then compare a licensed image encoder on CPU with the same encoder on compatible NVIDIA hardware using ONNX and TensorRT. Neither Catfield nor Dogfield currently deploys NVIDIA acceleration. No GPU performance gain or model quality improvement has been measured.

We would welcome advice on a suitable encoder, model export and profiling. We will retain the CPU baseline if the GPU does not provide a practical benefit.

Limitations

- Internal engineering pilot. Source photo redistribution and ownership are not verified. No photos are embedded in the public report.
- Labels are generated from transformations and distinct product IDs. No human-labeled near-identical color or size variants were evaluated.
- Product ID split prevents known product overlap, but broader product families and upstream photo provenance were not manually verified.
- This is SHA-256 and 64-bit difference hashing on CPU. No neural image encoder, training, ONNX, TensorRT or NVIDIA GPU has run.
- Threshold selected on development data only. Small held-out sample and weak negatives limit conclusions.
- Latency includes image decoding and both features in memory, excludes network download and disk reads. Five serial passes, no warm-up exclusion.
- No cloud compute was provisioned. Cost per 1,000 images and human review time are unmeasured.