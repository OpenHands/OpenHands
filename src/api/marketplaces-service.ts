import { AgentServerClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import type {
  AddMarketplaceRequest,
  CombinedMarketplaceCatalog,
  MarketplaceSource,
  ServerInstalledKind,
  UpdateMarketplaceRequest,
} from "#/types/marketplaces";

/**
 * Marketplace sources and their combined catalog on the local agent-server
 * (`/api/marketplaces`, software-agent-sdk #7225). The published typed client
 * does not cover them yet, so the generic `AgentServerClient` methods are
 * used, as the Canvas Apps service does.
 */
export const MARKETPLACES_BASE_PATH = "/api/marketplaces";

/** Adding, refreshing and installing clone a repository before answering. */
const CLONE_TIMEOUT = { timeoutSeconds: 120 };

function getClient(): AgentServerClient {
  return new AgentServerClient(getAgentServerClientOptions());
}

function path(name: string): string {
  return `${MARKETPLACES_BASE_PATH}/${encodeURIComponent(name)}`;
}

class MarketplacesService {
  static async list(): Promise<MarketplaceSource[]> {
    return getClient().get<MarketplaceSource[]>(MARKETPLACES_BASE_PATH);
  }

  static async add(request: AddMarketplaceRequest): Promise<MarketplaceSource> {
    return getClient().post<MarketplaceSource>(
      MARKETPLACES_BASE_PATH,
      request,
      CLONE_TIMEOUT,
    );
  }

  static async update(
    name: string,
    request: UpdateMarketplaceRequest,
  ): Promise<MarketplaceSource> {
    return getClient().patch<MarketplaceSource>(path(name), request);
  }

  static async remove(name: string): Promise<void> {
    await getClient().delete<unknown>(path(name));
  }

  static async refresh(name: string): Promise<MarketplaceSource> {
    return getClient().post<MarketplaceSource>(
      `${path(name)}/refresh`,
      {},
      CLONE_TIMEOUT,
    );
  }

  /** Every marketplace's entries, or one marketplace's when `name` is set. */
  static async getCatalog(name?: string): Promise<CombinedMarketplaceCatalog> {
    const query = name ? `?marketplace=${encodeURIComponent(name)}` : "";
    return getClient().get<CombinedMarketplaceCatalog>(
      `${MARKETPLACES_BASE_PATH}/catalog${query}`,
      CLONE_TIMEOUT,
    );
  }

  static async installEntry(
    marketplace: string,
    kind: ServerInstalledKind,
    name: string,
  ): Promise<void> {
    await getClient().post<unknown>(
      `${path(marketplace)}/install`,
      { kind, name },
      CLONE_TIMEOUT,
    );
  }
}

export default MarketplacesService;
