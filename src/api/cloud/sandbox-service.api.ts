import { getActiveBackend } from "../backend-registry/active-store";
import type { Backend } from "../backend-registry/types";
import { callCloudProxy } from "./proxy";
import type { CloudSandboxSpec, V1SandboxInfo } from "./sandbox-service.types";

function getActiveCloudBackend(): Backend {
  const active = getActiveBackend().backend;
  if (active.kind !== "cloud") {
    throw new Error("Cloud sandboxes call requires a cloud backend.");
  }
  return active;
}

/**
 * Batch-fetch cloud sandboxes by id. Mirrors OpenHands'
 * `SandboxService.batchGetSandboxes` by calling
 * `GET /api/v1/sandboxes?id=...` on the cloud backend, returning each
 * `SandboxInfo` (or null if not found).
 *
 * The returned `SandboxInfo.exposed_urls` carry the cloud-computed,
 * publicly-reachable URLs for the sandbox's services (VSCODE,
 * AGENT_SERVER, WORKER_*) — the GUI reads them directly instead of
 * asking the runtime for `/api/vscode/url`, which only knows its
 * internal localhost address.
 */
export async function batchGetCloudSandboxes(
  ids: string[],
): Promise<(V1SandboxInfo | null)[]> {
  if (ids.length === 0) return [];
  const backend = getActiveCloudBackend();
  const params = new URLSearchParams();
  for (const id of ids) params.append("id", id);
  const data = await callCloudProxy<(V1SandboxInfo | null)[]>({
    backend,
    method: "GET",
    path: `/api/v1/sandboxes?${params.toString()}`,
  });
  return data ?? [];
}

/** List only the sandbox specs the selected organization may use. */
export async function listCloudSandboxSpecs(
  backend: Backend,
  orgId: string | null,
): Promise<CloudSandboxSpec[]> {
  const specs: CloudSandboxSpec[] = [];
  let pageId: string | null = null;
  do {
    const params = new URLSearchParams({ limit: "100" });
    if (pageId) params.set("page_id", pageId);
    const page: { items: CloudSandboxSpec[]; next_page_id: string | null } =
      await callCloudProxy({
        backend,
        orgId,
        method: "GET",
        path: `/api/v1/sandbox-specs/search?${params}`,
      });
    specs.push(...page.items);
    pageId = page.next_page_id;
  } while (pageId);
  return specs;
}
