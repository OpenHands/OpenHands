import AutomationService from "#/api/automation-service/automation-service.api";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";

export function readFactoryCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
): Promise<MetricCardRead[]> {
  return AutomationService.readFactoryPageCards(factoryId, requests);
}

export function streamFactoryCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
  options: { signal?: AbortSignal; onCard: (card: MetricCardRead) => void },
): Promise<void> {
  return AutomationService.streamFactoryPageCardReads(
    factoryId,
    requests,
    options,
  );
}
