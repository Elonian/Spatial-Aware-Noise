import os
import json
import time
import hashlib
import numpy as np
import torch
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor, as_completed

from torch.utils.data import DataLoader, Dataset

from utils.utils import load_prompt, load_pick_prompt, load_pick_discard_prompt


# ---------------------------------------------------------------------------
# Helpers for parallel NPZ loading  (module-level for pickling by Pool)
# ---------------------------------------------------------------------------

def _load_single_npz(file_path):
    """Load one NPZ and return (arr_0_squeezed, arr_1_squeezed, arr_2_scalar)."""
    fc = np.load(file_path)
    return fc['arr_0'].squeeze(), fc['arr_1'].squeeze(), fc['arr_2'].item()


def _load_npz_indexed(args):
    """Wrapper for multiprocessing.Pool — accepts (index, filepath)."""
    idx, fp = args
    try:
        fc = np.load(fp)
        return idx, fc['arr_0'].squeeze(), fc['arr_1'].squeeze(), fc['arr_2'].item()
    except Exception as e:
        print(f"[NoiseDataset] WARNING: failed to load {fp}: {e}")
        return idx, None, None, None


def _compute_cache_key(data_dir, n_files):
    """Deterministic cache key from directory path + file count."""
    tag = f"{os.path.abspath(data_dir)}|{n_files}"
    return hashlib.md5(tag.encode()).hexdigest()[:12]


class NoiseDataset(Dataset):
    """High-performance noise-pair dataset.

    Optimisations vs. the original implementation:
    1. All data stored in **contiguous numpy arrays** (shape [N, C, H, W])
       instead of Python lists → zero-copy `__getitem__`, DataLoader
       workers share physical pages via copy-on-write after fork.
    2. First-load uses **multiprocessing.Pool** (bypasses GIL for the
       CPU-bound zlib decompression inside each NPZ).
    3. Consolidated **.npy cache** written after first load.  On subsequent
       runs the cache is **memory-mapped** (`mmap_mode='r'`) so startup
       takes <2 s regardless of dataset size — the OS pages in data lazily.
    4. `__getitem__` returns **torch.Tensor** views directly (no per-sample
       numpy→torch conversion during DataLoader collation).
    """

    def __init__(self,
                 prompt_version='pick',
                 pick=False,
                 all_file=False,
                 discard=False,
                 data_dir=None,
                 prompt_path=None,
                 num_load_workers=16,
                 ):

        # self.prompt_file = load_prompt(prompt_path, prompt_version)

        if pick:
            if discard:
                self.data_dict, self.bad_index_list = load_pick_discard_prompt(prompt_path)
            else:
                self.data_dict = load_pick_prompt(prompt_path)
        else:
            self.prompt_file, self.seed_file = load_prompt(prompt_path, prompt_version)

        self.pick = pick
        self.num_load_workers = num_load_workers

        if all_file:
            self.dir_path = [os.path.join(data_dir, path)
                             for path in os.listdir(data_dir)]
            self.file_paths = []
            for dir in self.dir_path:
                self.file_paths.extend(
                    [os.path.join(dir, path) for path in os.listdir(dir)])
        else:
            self.file_paths = [os.path.join(data_dir, path)
                               for path in os.listdir(data_dir)]

        self.data_dir = data_dir

        # Contiguous arrays — set by the loaders below
        self.original_noise_data = None   # np.ndarray [N, C, H, W]
        self.optimized_noise_data = None  # np.ndarray [N, C, H, W]
        self.prompt_list = []             # list[str]

        # Pre-computed torch tensor views (created once, shared across workers)
        self._orig_tensor = None
        self._opt_tensor = None

        # Legacy list aliases (kept for any external code that accesses them)
        self.original_noise_list = []
        self.optimized_noise_list = []

        # when you need to discard bad samples, you should comment the line below
        if not discard and not pick:
            self.set_npz()

        if not discard and pick:
            self.set_pick_npz()

        if discard and pick:
            self.set_pick_discard_npz()


    # -------------------------------------------------------------------
    # Tensor view helpers
    # -------------------------------------------------------------------
    def _make_tensor_views(self):
        """Wrap the contiguous numpy arrays as non-copying torch tensors."""
        if self.original_noise_data is not None:
            self._orig_tensor = torch.from_numpy(self.original_noise_data)
            self._opt_tensor = torch.from_numpy(self.optimized_noise_data)
        else:
            self._orig_tensor = None
            self._opt_tensor = None

    def _lookup_pick_prompt(self, key):
        """Resolve prompt for pick-mode indices, tolerant to int/str key types."""
        prompt = self.data_dict.get(key)
        if prompt is None:
            prompt = self.data_dict.get(str(key))
        return prompt

    # -------------------------------------------------------------------
    # Cache helpers — save / load consolidated .npy files so subsequent
    # runs start almost instantly instead of re-reading thousands of NPZs.
    # -------------------------------------------------------------------
    def _cache_dir(self):
        """Return (and create) cache directory next to the data folder."""
        d = os.path.join(os.path.dirname(self.data_dir.rstrip('/')), '_npz_cache')
        os.makedirs(d, exist_ok=True)
        return d

    def _try_load_cache(self):
        """Try to load consolidated cache with memory-mapping.

        When successful the numpy arrays stay memory-mapped (mmap_mode='c'
        = copy-on-write) so the OS pages data in lazily.  This means the
        dataset is "ready" in <2 s and actual I/O happens only when a
        sample is first accessed — perfect for DataLoader with prefetch.
        """
        cdir = self._cache_dir()
        key = _compute_cache_key(self.data_dir, len(self.file_paths))
        orig_path = os.path.join(cdir, f'{key}_original.npy')
        opt_path  = os.path.join(cdir, f'{key}_optimized.npy')
        idx_path  = os.path.join(cdir, f'{key}_indices.npy')

        if not (os.path.isfile(orig_path) and os.path.isfile(opt_path)
                and os.path.isfile(idx_path)):
            return False

        t0 = time.time()
        print(f"[NoiseDataset] Loading from cache ({key}) ...", flush=True)

        # Memory-map the big arrays — virtually instant
        cached_original = np.load(orig_path, mmap_mode='c')
        cached_optimized = np.load(opt_path, mmap_mode='c')
        indices = np.load(idx_path)  # small, load fully

        if len(cached_original) != len(indices) or len(cached_optimized) != len(indices):
            print(
                "[NoiseDataset] Cache shape/index mismatch; fallback to NPZ load.",
                flush=True,
            )
            return False

        n = len(indices)
        # Resolve prompts; if cache indices are stale/corrupt, fallback.
        prompt_list = []
        missing = 0
        first_missing = None
        for idx in indices:
            key = int(idx)
            prompt = self._lookup_pick_prompt(key)
            if prompt is None:
                missing += 1
                if first_missing is None:
                    first_missing = key
                continue
            prompt_list.append(prompt)

        if missing:
            print(
                f"[NoiseDataset] Cache contains {missing} unmapped prompt indices "
                f"(first: {first_missing}); fallback to NPZ load.",
                flush=True,
            )
            return False

        self.original_noise_data = cached_original
        self.optimized_noise_data = cached_optimized
        self.prompt_list = prompt_list

        # Build torch tensor views over the mmap'd arrays
        self._make_tensor_views()

        elapsed = time.time() - t0
        print(f"[NoiseDataset] Cache loaded (mmap): {n:,} samples in "
              f"{elapsed:.1f}s", flush=True)
        return True

    def _save_cache(self, originals_arr, optimized_arr, indices_arr):
        """Persist consolidated arrays as .npy for next-time instant load."""
        cdir = self._cache_dir()
        key = _compute_cache_key(self.data_dir, len(self.file_paths))
        t0 = time.time()
        np.save(os.path.join(cdir, f'{key}_original.npy'),  originals_arr)
        np.save(os.path.join(cdir, f'{key}_optimized.npy'), optimized_arr)
        np.save(os.path.join(cdir, f'{key}_indices.npy'),   indices_arr)
        elapsed = time.time() - t0
        print(f"[NoiseDataset] Cache saved in {elapsed:.1f}s → {cdir}/",
              flush=True)

    # -------------------------------------------------------------------
    # Fast parallel loaders  (multiprocessing for CPU-bound decompression)
    # -------------------------------------------------------------------

    def _parallel_load_npzs(self, file_paths):
        """Load NPZ files using multiprocessing.Pool (bypasses GIL).

        Returns (originals_arr, optimized_arr, indices_arr) as contiguous
        numpy arrays of shape [N, ...].
        """
        from tqdm import tqdm
        n = len(file_paths)
        workers = min(self.num_load_workers, n, os.cpu_count() or 4)

        print(f"[NoiseDataset] Loading {n:,} NPZ files with {workers} "
              f"worker processes ...", flush=True)
        t0 = time.time()

        # Build indexed args for pool
        indexed_args = list(enumerate(file_paths))

        # Use multiprocessing for true parallelism (NPZ decompression is
        # CPU-bound; threads would be serialised by the GIL).
        # chunksize amortises IPC overhead — 64 is a good sweet-spot for
        # 40-80 K small files.
        chunksize = max(1, n // (workers * 8))

        # Allocate result slots
        first_loaded = False
        sample_shape = None
        sample_dtype = None
        originals_arr = None
        optimized_arr = None
        indices_arr = np.empty(n, dtype=np.int64)
        valid_mask = np.zeros(n, dtype=bool)

        loaded_count = 0
        failed_count = 0

        with Pool(processes=workers) as pool:
            for result in tqdm(
                pool.imap_unordered(_load_npz_indexed, indexed_args,
                                    chunksize=chunksize),
                total=n, desc="Loading NPZs", unit="file",
            ):
                slot_idx, orig, opt, data_idx = result
                if orig is None:
                    failed_count += 1
                    continue

                # Lazy-allocate arrays once we know sample shape
                if not first_loaded:
                    sample_shape = orig.shape
                    sample_dtype = orig.dtype
                    originals_arr = np.empty((n, *sample_shape),
                                            dtype=sample_dtype)
                    optimized_arr = np.empty((n, *sample_shape),
                                            dtype=sample_dtype)
                    first_loaded = True

                originals_arr[slot_idx] = orig
                optimized_arr[slot_idx] = opt
                indices_arr[slot_idx] = data_idx
                valid_mask[slot_idx] = True
                loaded_count += 1

        elapsed = time.time() - t0
        rate = loaded_count / elapsed if elapsed > 0 else 0
        print(f"[NoiseDataset] Loaded {loaded_count:,} samples in "
              f"{elapsed:.1f}s ({rate:.0f} files/s)"
              + (f" — {failed_count} failures" if failed_count else ""),
              flush=True)

        if loaded_count == 0 or originals_arr is None or optimized_arr is None:
            raise RuntimeError(
                "[NoiseDataset] Failed to load any NPZ files; cannot build dataset."
            )

        # Drop failed/unfilled slots so downstream code never reads
        # uninitialized indices (which can cause invalid prompt lookups).
        if failed_count:
            keep_slots = np.nonzero(valid_mask)[0]
            originals_arr = np.ascontiguousarray(originals_arr[keep_slots])
            optimized_arr = np.ascontiguousarray(optimized_arr[keep_slots])
            indices_arr = np.ascontiguousarray(indices_arr[keep_slots])

        return originals_arr, optimized_arr, indices_arr

    def set_pick_npz(self):
        """Load all NPZ files using multiprocessing + consolidated cache."""
        # 1) Try cache first
        if hasattr(self, 'data_dir') and self._try_load_cache():
            return

        # 2) Parallel load from individual NPZs
        originals_arr, optimized_arr, indices_arr = \
            self._parallel_load_npzs(self.file_paths)

        expected_n = len(self.file_paths)
        loaded_n = len(indices_arr)
        if loaded_n != expected_n:
            print(
                f"[NoiseDataset] Warning: loaded {loaded_n:,}/{expected_n:,} "
                "NPZ samples; dropped failed files.",
                flush=True,
            )

        # Guard against out-of-dict indices (from mismatched/corrupt NPZs).
        keep_mask = np.ones(loaded_n, dtype=bool)
        prompt_list = []
        for i, idx in enumerate(indices_arr):
            key = int(idx)
            prompt = self._lookup_pick_prompt(key)
            if prompt is None:
                keep_mask[i] = False
                continue
            prompt_list.append(prompt)

        missing_prompt_count = int((~keep_mask).sum())
        if missing_prompt_count:
            print(
                f"[NoiseDataset] Warning: dropped {missing_prompt_count} samples "
                "with missing prompt indices.",
                flush=True,
            )
            originals_arr = np.ascontiguousarray(originals_arr[keep_mask])
            optimized_arr = np.ascontiguousarray(optimized_arr[keep_mask])
            indices_arr = np.ascontiguousarray(indices_arr[keep_mask])

        # 3) Store contiguous arrays + build prompt list
        self.original_noise_data = originals_arr
        self.optimized_noise_data = optimized_arr
        self.prompt_list = prompt_list

        # Build torch tensor views
        self._make_tensor_views()

        # 4) Save cache for next run
        if len(indices_arr) == expected_n and missing_prompt_count == 0:
            try:
                self._save_cache(originals_arr, optimized_arr, indices_arr)
            except Exception as e:
                print(f"[NoiseDataset] Warning: cache save failed: {e}",
                      flush=True)
        else:
            print(
                "[NoiseDataset] Warning: skip cache save because current load "
                "is incomplete/filtered.",
                flush=True,
            )

        print("Finish Loading Data !!!")

    def set_pick_discard_npz(self):
        """Load NPZ files, filtering out bad indices."""
        originals_arr, optimized_arr, indices_arr = \
            self._parallel_load_npzs(self.file_paths)

        # Filter out bad indices
        n = len(indices_arr)
        keep_mask = np.ones(n, dtype=bool)
        prompts_temp = []
        for i in range(n):
            idx = int(indices_arr[i])
            if idx in self.bad_index_list:
                keep_mask[i] = False
                continue
            prompt = self._lookup_pick_prompt(idx)
            if prompt is None:
                keep_mask[i] = False
                continue
            else:
                prompts_temp.append(prompt)

        self.original_noise_data = np.ascontiguousarray(
            originals_arr[keep_mask])
        self.optimized_noise_data = np.ascontiguousarray(
            optimized_arr[keep_mask])
        self.prompt_list = prompts_temp

        self._make_tensor_views()

        kept = int(keep_mask.sum())
        print(f"[NoiseDataset] Kept {kept:,} samples "
              f"(discarded {n - kept:,})", flush=True)
        print("Finish Loading Data !!!")

    def set_npz(self):
        """Load NPZ files (non-pick mode)."""
        originals_arr, optimized_arr, indices_arr = \
            self._parallel_load_npzs(self.file_paths)

        keep_mask = np.ones(len(indices_arr), dtype=bool)
        prompt_list = []
        prompt_total = len(self.prompt_file)
        for i, idx in enumerate(indices_arr):
            key = int(idx)
            if key < 0 or key >= prompt_total:
                keep_mask[i] = False
                continue
            prompt_list.append(self.prompt_file[key])

        invalid_prompt_count = int((~keep_mask).sum())
        if invalid_prompt_count:
            print(
                f"[NoiseDataset] Warning: dropped {invalid_prompt_count} samples "
                "with invalid prompt indices (non-pick mode).",
                flush=True,
            )
            originals_arr = np.ascontiguousarray(originals_arr[keep_mask])
            optimized_arr = np.ascontiguousarray(optimized_arr[keep_mask])

        self.original_noise_data = originals_arr
        self.optimized_noise_data = optimized_arr
        self.prompt_list = prompt_list

        self._make_tensor_views()
        print("Finish Loading Data !!!")

    def __getitem__(self, idx):
        # Return torch tensors directly — avoids per-sample numpy→torch
        # conversion during DataLoader collation.
        if self._orig_tensor is not None:
            return (self._orig_tensor[idx],
                    self._opt_tensor[idx],
                    self.prompt_list[idx])
        # Fallback for edge cases
        return (torch.from_numpy(self.original_noise_data[idx].copy()),
                torch.from_numpy(self.optimized_noise_data[idx].copy()),
                self.prompt_list[idx])

    def __len__(self):
        return len(self.prompt_list)
