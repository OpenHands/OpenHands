import { getActiveBackend } from "../backend-registry/active-store";
import { callCloudProxy } from "./proxy";

/**
 * The ids of the flavors the signed-in user may open on the active Cloud
 * backend, for the organization they are working in. The server decides; a flavor that
 * is not listed is not available to this user.
 */
export async function listCloudFlavors(): Promise<string[]> {
  const data = await callCloudProxy<{ items: { id: string }[] }>({
    backend: getActiveBackend().backend,
    method: "GET",
    path: "/api/v1/flavors",
  });
  return (data?.items ?? []).map((item) => item.id);
}
