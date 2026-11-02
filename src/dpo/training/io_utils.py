"""I/O utilities for DPO training: crash-safe writes and startup checks."""
import os
import time
from pathlib import Path


def _robust_write(path, writer_fn, *, retries: int = 1, sleep_s: float = 2.0):
    """Atomic+retry write guard for transient filesystem flaps.

    Writes via tmp file + os.replace. On OSError (e.g. Lustre permission flap),
    retries once after a short sleep. Logs and returns False on persistent
    failure — caller must treat this as "skip this write, continue training".

    Args:
        path: Final destination Path.
        writer_fn: Callable taking an opened file-like object OR a tmp Path;
                   use torch.save(obj, tmp) style via lambda.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(retries + 1):
        try:
            writer_fn(tmp)
            os.replace(tmp, path)
            return True
        except OSError as e:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            if attempt < retries:
                print(f"  [robust_write] transient I/O error on {path.name}: "
                      f"{e}; retry {attempt + 1}/{retries} in {sleep_s}s")
                time.sleep(sleep_s)
            else:
                print(f"  [robust_write] WARNING: failed to write {path} "
                      f"after {retries + 1} attempts: {e}. Skipping.")
                return False
    return False


def _probe_writable(save_path: Path) -> None:
    """Fail-fast check that save_path is writable at startup.

    Distinguishes a misconfigured save_dir (fatal) from mid-run Lustre flaps
    (which _robust_write handles).
    """
    probe = save_path / ".write_probe"
    try:
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        raise RuntimeError(
            f"save_path {save_path} is not writable at startup: {e}. "
            f"This is likely a config error (not a transient flap). Aborting."
        ) from e
