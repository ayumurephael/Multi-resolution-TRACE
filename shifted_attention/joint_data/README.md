# Training data for joint MR-TRACE

The training loader needs the original read-only release and the newly compiled public cache. It has no dependency on the generator or on the private audit path. Its public input tensors are physical, unclipped float64 readings with the original observation masks and clocks. Binary labels keep the original observation and visibility conventions.

## Offline compilation

Use the Linux machine that produced the archived data. Use the pinned [generator checkout](https://github.com/ayumurephael/Data-Generator/tree/3b31e5a33301e04f8606b601302814d08711d55e), the original NumPy and CUDA solver environment, and four separate directories for source, input release, output cache and private audit. Set `GEN`, `OLD` and `CACHE` to absolute paths. The private directory defaults to `${CACHE}-audit`. Restrict access to this directory and the original generator's private archives.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$GEN:${PYTHONPATH:-}"
export SSTER_GP_DEVICE=cuda CUDA_VISIBLE_DEVICES=0,1,2
args=(--src "$GEN" --release "$OLD" --cache "$CACHE" --seed 17)
python -u -m shifted_attention.joint_data "${args[@]}" --stage probe
python -u -m shifted_attention.joint_data "${args[@]}" --stage prepare --workers 64
python -u -m shifted_attention.joint_data "${args[@]}" --stage pilot --workers 6 --gpu-workers 3 --solver-workers 48
for split in train validation; do
    python -u -m shifted_attention.joint_data "${args[@]}" --stage "$split" --workers 6 --gpu-workers 3 --solver-workers 48
done
```

The pilot supplies steps 1–32, 14985–15016 and 29969–30000 plus 24 fully observed 8192×128 main samples and three 65536×128 parents. Warm-up can use steps 1–8. A pilot has a distinct marker and cannot be used as a production cache. Prepare and build the test split with `--stage test` only for evaluation under a frozen protocol. The production stage must not read test targets.

The `--workers` budget covers parent CPU simulation with peak profiling and a RAM cap. `--gpu-workers` is the number of CUDA factorization processes. For direct one-process-per-worker replay use `--solver-workers 0`. Positive values give CPU solvers independent shared-memory slots, one for each CPU solver, brokered through the stated CUDA process count. Each Cholesky batch keeps its original number of channels, precision, jitter, bad-matrix fallback, GP innovations and grid. All regenerated public tensors are compared element for element. Neither path permits approximating public readings by reversing the clipped normalized release. CUDA used during generation cannot generally be replaced by a CPU decomposition. Distinct GPU ordinals refer to the visible-device list.

For a preflight comparison on a sealed pilot, run `python -m shifted_attention.joint_data.gp_check --release "$OLD" --cache "$CACHE" --clients 10 --take 12` with one visible GPU. This compares the raw-reading hashes of 48 distinct records. It measures isolated solver time. Disk waits, compressed original samples, IPC initialization, archive checks and publication still contribute to the full build time.

Resume a failed build using the exact same arguments, cache and version. Complete receipts are checked before reuse. A mismatch stops the build and records the failing UID and environment in the private failure ledger. Files without receipts remain uncommitted. Never run two producers for one split concurrently. For a multi-seed study pass `--extra-seeds 29 43` from the start for every stage with a fresh output root. The union of old IDs is replayed once. Parent worlds and their splits stay fixed.

## Contracts and acceptance

* `plans/<split>/` contains seed-specific ID and paired-view schedules. The historical 720,000-element seed-17 sequence has two distinct SHA-256 values. `bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d` hashes little-endian unsigned 32-bit legacy indices. `02968b53ef27f302618368a5b890c1234496e8d9c4563dbf7e1dcd0aecfaee0a` hashes ASCII IDs with one LF per ID. New arrays use signed 64-bit indices. Seed-17 paired-view schedule digest is `b3c2ed67d6190b289931b00a7b20462c88da1546719f29b0c82380c3a7ec0b59`.
* `raw-replay-v1/<split>/` contains physical readings and the original public side arrays. Side records use observed, time, channel_valid, Y, Y_known, R, R_known, E in this order. Time is little-endian float64 and the masks are bytes. Every record is bound to the source ID, source index and original manifest digest.
* `parent-tsad-v1/<split>/` contains distinct continuous trajectories at 2048, 8192, 16384, 32768 and 65536 points. Width, length, mechanism and duration quotas use seed 17 across all training runs. Each parent has a separate two-row byte payload for truth and known points. The private audit records retries, schedules, start and stop phases, duration coverage, known points, empty cells and other diagnostic counts. None of these affect selection.
* `root-crops-v1/<split>/` contains 30,000 reference/crop intervals per training seed, plus one challenge crop per selected evaluation ID in ascending UID order. Short-branch targets are stored by channel in the signed-index structured array. Evaluation uses seed 17. A short-label known bit can never exceed the original eligibility and known bits. The challenge set includes events after thinning, including hidden direct roots.
* Each transaction has `manifest.jsonl`, `index.npy`, `audit.json` and a final `_SUCCESS`. A pilot uses a `pilot.` prefix and `_PILOT`. Each `plans/<split>/_SUCCESS` binds all three parts. Use `JointData.hashes` in checkpoint contracts. Inspect the private peak and diagnostic ledgers separately for resource and coverage statistics.

```python
from shifted_attention.joint_data import JointData

ds = JointData(release_root, cache_root, split="train", seed=17)
step = 1
indices = ds.order[24*(step-1):24*step]
main = ds[int(indices[0])]
short = ds.short(step)
for parent_id, length, channels, tile, rate in ds.pairs[step-1]:
    parent = ds.parent_lazy(int(parent_id))
    # Read only the two physical windows and the tile's labels in training_pair.
```

An index is always the original release index. Iterate `ds.order` to visit the selected subset. The loader intentionally has no implicit sequential iteration. The lazy parent mapping is private copy-on-write. Applying an in-memory transform cannot alter a future load. The eager `parent(i, start, stop, target=(a,b))` variant accepts absolute half-open coordinates with target inside the read extent. References are separate arrays for normalization only. Never pass indices, IDs, root labels, event intervals, anchor choices or supervision masks into feature extraction.