import AutomationService from "#/api/automation-service/automation-service.api";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";
import { readFixtureCards } from "./fixture-reads";
import { isSampleCardId } from "./fixtures";

export async function readFactoryCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
): Promise<MetricCardRead[]> {
  const samples = requests.filter(({ cardId }) => isSampleCardId(cardId));
  const live = requests.filter(({ cardId }) => !isSampleCardId(cardId));
  const [sampleReads, liveReads] = await Promise.all([
    readFixtureCards(factoryId, samples),
    live.length > 0
      ? AutomationService.readFactoryPageCards(factoryId, live)
      : [],
  ]);
  return [...sampleReads, ...liveReads];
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
