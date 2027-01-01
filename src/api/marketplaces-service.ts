import { MarketplacesClient } from "@openhands/typescript-client/clients";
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
 * (`/api/marketplaces`). The client allows two minutes per request, since
 * adding, refreshing and installing clone a repository before answering.
 */
function getClient(): MarketplacesClient {
  return new MarketplacesClient(getAgentServerClientOptions());
}

class MarketplacesService {
  static async list(): Promise<MarketplaceSource[]> {
    return getClient().listMarketplaces();
  }

  static async add(request: AddMarketplaceRequest): Promise<MarketplaceSource> {
    return getClient().addMarketplace(request);
  }

  static async update(
    name: string,
    request: UpdateMarketplaceRequest,
  ): Promise<MarketplaceSource> {
    return getClient().updateMarketplace(name, request);
  }

  static async remove(name: string): Promise<void> {
    await getClient().removeMarketplace(name);
  }

  static async refresh(name: string): Promise<MarketplaceSource> {
    return getClient().refreshMarketplace(name);
  }

  /** Every marketplace's entries and errors. */
  static async getCatalog(): Promise<CombinedMarketplaceCatalog> {
    return getClient().getCatalog();
  }

  /** Install any entry but a template, behind the server's trust check. */
  static async installEntry(
    marketplace: string,
    request: InstallMarketplaceEntryRequest,
  ): Promise<void> {
    await getClient().installEntry(marketplace, request);
  }
}

export default MarketplacesService;
