import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

/** Zombies retain a process-group id but cannot hold ports or run cleanup. */
export function groupAlive(
  pgid,
  {
    platform = process.platform,
    signal = process.kill,
    procRoot = "/proc",
    readDirectory = readdirSync,
    readStat = (path) => readFileSync(path, "utf8"),
  } = {},
) {
  if (!Number.isSafeInteger(pgid) || pgid <= 0) return false;
  try {
    signal(-pgid, 0);
  } catch (error) {
    // Permission failures do not establish that a group is dead.
    return error.code !== "ESRCH";
  }
  if (platform !== "linux") return true;
  try {
    let previous;
    for (let scan = 0; scan < 2; scan++) {
      const members = new Set();
      const entries = readDirectory(procRoot).filter((name) =>
        /^\d+$/.test(name),
      );
      for (const name of entries) {
        let stat;
        try {
          stat = readStat(join(procRoot, name, "stat"));
        } catch (error) {
          // A process may exit between enumeration and reading its stat. It
          // cannot keep this group alive; other read failures remain uncertain.
          if (error.code === "ENOENT" || error.code === "ESRCH") continue;
          throw error;
        }
        const close = stat.lastIndexOf(")");
        const fields = stat
          .slice(close + 2)
          .trim()
          .split(/\s+/);
        const processGroup = Number(fields[2]);
        if (
          close < 0 ||
          !stat.startsWith(`${name} (`) ||
          !/^[RSDZTtWXxIPK]$/.test(fields[0]) ||
          !/^-?\d+$/.test(fields[2]) ||
          !Number.isSafeInteger(processGroup)
        ) {
          return true;
        }
        // Linux may report pgrp -1 during exit. Valid nonpositive values cannot
        // belong to our positive target group; malformed metadata stays unsafe.
        if (processGroup !== pgid) continue;
        members.add(name);
        if (fields[0] !== "Z" && fields[0] !== "X" && fields[0] !== "x")
          return true;
      }
      // Require a stable, nonempty dead group in both scans. Ambient /proc
      // churn is irrelevant, but changing target membership or an unseen
      // group after kill(0) is not permission to purge.
      if (
        members.size === 0 ||
        (previous &&
          (members.size !== previous.size ||
            [...members].some((name) => !previous.has(name))))
      )
        return true;
      previous = members;
    }
    return false;
  } catch {
    return true;
  }
}

/** Never delete credentials/state or release a claim while a port remains open. */
export function privatePurgeAllowed(launcherStopped, ports) {
  const states = Object.values(ports);
  return (
    launcherStopped === true &&
    states.length > 0 &&
    states.every((state) => state === "closed")
  );
}

/**
 * Signal a whole process group without relying on permissions that exclude the
 * caller's own child processes.
 *
 * `kill(-pgid)` fails with EPERM whenever any member of the group runs under a
 * different uid: the macOS browser is a Chromium helper with its own uid
 * sandbox, so stopping a run whose service groups include the browser raised
 * EPERM and aborted the restart. A member that already went away between the
 * liveness check and the signal raises ESRCH the same way. Both mean "this call
 * could not signal the group", so members are signalled individually where the
 * caller may, and then the group is checked again. Windows has no process
 * groups for the caller's own children, so it falls back to taskkill.
 */
export function signalGroup(
  pgid,
  signal,
  {
    signalProcess = process.kill,
    readDirectory = readdirSync,
    readStat = (path) => readFileSync(path, "utf8"),
    platform = process.platform,
    killTree = (pid) =>
      spawnSync("taskkill", ["/T", "/F", "/PID", String(pid)], {
        stdio: "ignore",
      }),
    listDarwinProcesses = () => {
      const result = spawnSync("ps", ["-axo", "pid=,pgid="], {
        encoding: "utf8",
      });
      if (result.status !== 0) return [];
      return result.stdout
        .split("\n")
        .map((line) => line.trim().split(/\s+/).map(Number))
        .filter(
          ([pid, group]) =>
            Number.isSafeInteger(pid) &&
            pid > 0 &&
            Number.isSafeInteger(group) &&
            group > 0,
        );
    },
  } = {},
) {
  if (!Number.isSafeInteger(pgid) || pgid <= 0 || signal === 0) return;
  try {
    signalProcess(-pgid, signal);
    return;
  } catch (error) {
    if (error.code !== "EPERM" && error.code !== "ESRCH") throw error;
  }
  if (platform === "win32") {
    try {
      killTree(pgid);
    } catch {
      // taskkill is best effort: the liveness loop reports what is left.
    }
    return;
  }
  if (platform === "darwin") {
    // macOS has no /proc. `ps` is the only way to find the group members whose
    // own uid keeps `kill(-pgid)` at EPERM.
    for (const [pid, group] of listDarwinProcesses()) {
      if (group !== pgid) continue;
      try {
        signalProcess(pid, signal);
      } catch {
        // Another member's failure (permissions, or it just exited) must not
        // stop the rest of the group from being signalled.
      }
    }
    return;
  }
  if (platform !== "linux") return;
  for (const name of readDirectory("/proc")) {
    if (!/^\d+$/.test(name)) continue;
    let stat;
    try {
      stat = readStat(`/proc/${name}/stat`);
    } catch {
      continue;
    }
    const close = stat.lastIndexOf(")");
    if (close < 0) continue;
    const processGroup = Number(
      stat
        .slice(close + 2)
        .trim()
        .split(/\s+/)[2],
    );
    // Never feed 0 (or another malformed value) to kill(2): signal 0 to pid 0
    // probes the caller's own process group.
    if (
      !Number.isSafeInteger(processGroup) ||
      processGroup <= 0 ||
      processGroup !== pgid
    )
      continue;
    try {
      signalProcess(Number(name), signal);
    } catch {
      // Another member's failure (permissions, or it just exited) must not
      // stop the rest of the group from being signalled.
    }
  }
}
