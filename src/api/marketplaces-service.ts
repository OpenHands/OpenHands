import { AgentServerClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import type {
  AddMarketplaceRequest,
  CombinedMarketplaceCatalog,
  InstallMarketplaceEntryRequest,
  MarketplaceSource,
  UpdateMarketplaceRequest,
} from "#/types/marketplaces";

/**
 * Marketplace sources and their combined catalog on the local agent-server
 * (`/api/marketplaces`, software-agent-sdk #7225). The published typed client
 * does not cover them yet, so the generic `AgentServerClient` methods are
 * used, as the Canvas Apps service does.
 */
const MARKETPLACES_BASE_PATH = "/api/marketplaces";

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

  /** Every marketplace's entries and errors. */
  static async getCatalog(): Promise<CombinedMarketplaceCatalog> {
    return getClient().get<CombinedMarketplaceCatalog>(
      `${MARKETPLACES_BASE_PATH}/catalog`,
      CLONE_TIMEOUT,
    );
  }

  /** Install any entry but a template, behind the server's trust check. */
  static async installEntry(
    marketplace: string,
    request: InstallMarketplaceEntryRequest,
  ): Promise<void> {
    await getClient().post<unknown>(
      `${path(marketplace)}/install`,
      request,
      CLONE_TIMEOUT,
    );
  }
}

export default MarketplacesService;
