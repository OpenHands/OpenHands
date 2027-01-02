import { existsSync, statfsSync } from "node:fs";
import { dirname } from "node:path";

// Mirrors INVALID_SHARED_DEFAULTS_CODE in scripts/shared-defaults.mjs without
// a cross-directory relative import (dev has electron/lib -> ../../scripts,
// while packaged builds place scripts/ beside main.mjs under Resources/app/).
export const INVALID_SHARED_DEFAULTS_CODE = "ERR_INVALID_SHARED_DEFAULTS";

export const STARTUP_PORTS_HINT =
  " Ensure ports 8000, 18000, and 18001 are free, then try again.";

const DISK_FULL_CODE = "ENOSPC";

function formatBytes(bytes) {
  // Rounding a few free blocks down to "0 MB" would read as a full disk.
  if (bytes > 0 && bytes < 1024 ** 2) return "less than 1 MB";
  const gigabytes = bytes / 1024 ** 3;
  return gigabytes >= 1
    ? `${gigabytes.toFixed(1)} GB`
    : `${Math.round(bytes / 1024 ** 2)} MB`;
}

/** The deepest directory on the way to `path` that already exists. */
function nearestExistingDir(path) {
  let dir = path;
  while (!existsSync(dir) && dirname(dir) !== dir) dir = dirname(dir);
  return dir;
}

/**
 * Say what is full on the disk a write failed on. "No space left on device"
 * also covers a disk that has free space but no free inodes, so report the
 * measured values instead of leaving the user to guess.
 *
 * @param {unknown} path The path the failed write names, if any.
 * @param {(path: string) => { bsize: number, bavail: number, files: number, ffree: number }} readDisk
 * @returns {string}
 */
function describeFullDisk(path, readDisk) {
  const fallback =
    " Free up space on the disk that holds your OpenHands data" +
    " (check `df -h` and `df -i`), then try again.";
  if (typeof path !== "string" || !path) return fallback;

  const dir = nearestExistingDir(path);
  let disk;
  try {
    disk = readDisk(dir);
  } catch {
    return fallback;
  }
  const free = formatBytes(disk.bavail * disk.bsize);
  if (disk.bavail === 0) {
    return ` The disk that holds ${dir} has no free space. Free up space there, then try again.`;
  }
  // `files` is 0 on filesystems that do not limit inodes.
  if (disk.files > 0 && disk.ffree === 0) {
    return (
      ` The disk that holds ${dir} has ${free} free but no free inodes,` +
      " so it cannot store new files. Delete files you no longer need there" +
      " (check `df -i`), then try again."
    );
  }
  return (
    ` The disk that holds ${dir} reports ${free} free.` +
    " Check its space, inode and quota limits (`df -h`, `df -i`), then try again."
  );
}

/**
 * Format a desktop startup error for the splash screen and boot log.
 * Config-shape and full-disk errors have nothing to do with port conflicts,
 * so they do not get the generic ports hint; port conflicts and other
 * startup failures keep it.
 *
 * @param {unknown} err
 * @param {typeof statfsSync} [readDisk] Reads the free space of a directory's disk.
 * @returns {string}
 */
export function formatStartupFailureSummary(err, readDisk = statfsSync) {
  const message =
    err instanceof Error ? err.message : String(err ?? "Unknown startup error");
  const code =
    typeof err === "object" && err !== null && "code" in err ? err.code : null;
  if (code === INVALID_SHARED_DEFAULTS_CODE) {
    return message;
  }
  if (code === DISK_FULL_CODE) {
    return (
      message + describeFullDisk("path" in err ? err.path : null, readDisk)
    );
  }
  return message + STARTUP_PORTS_HINT;
}
