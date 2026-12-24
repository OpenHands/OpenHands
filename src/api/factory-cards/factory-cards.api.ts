import AutomationService from "#/api/automation-service/automation-service.api";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";
import { readFixtureCards } from "./fixture-reads";
import { isSampleCardId } from "./fixtures";

/** The most cards the service reads in one request; a page holds up to 100 placements. */
const MAX_CARDS_PER_READ = 20;

function inBatches<T>(items: readonly T[]): T[][] {
  const batches: T[][] = [];
  for (let start = 0; start < items.length; start += MAX_CARDS_PER_READ) {
    batches.push(items.slice(start, start + MAX_CARDS_PER_READ));
  }
  return batches;
}

export async function readFactoryCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
): Promise<MetricCardRead[]> {
  const samples = requests.filter(({ cardId }) => isSampleCardId(cardId));
  const live = requests.filter(({ cardId }) => !isSampleCardId(cardId));
  const [sampleReads, ...liveReads] = await Promise.all([
    readFixtureCards(factoryId, samples),
    ...inBatches(live).map((batch) =>
      AutomationService.readFactoryPageCards(factoryId, batch),
    ),
  ]);
  return [...sampleReads, ...liveReads.flat()];
}

export async function streamFactoryCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
  options: { signal?: AbortSignal; onCard: (card: MetricCardRead) => void },
): Promise<void> {
  const batches = inBatches(requests);
  if (batches.length <= 1) {
    return AutomationService.streamFactoryPageCardReads(
      factoryId,
      requests,
      options,
    );
  }
  // The caller reconnects when the stream ends, so the first batch to end or
  // fail ends them all: the reconnect then opens every batch again.
  const controller = new AbortController();
  const abort = () => controller.abort();
  options.signal?.addEventListener("abort", abort);
  try {
    return await Promise.race(
      batches.map((batch) =>
        AutomationService.streamFactoryPageCardReads(factoryId, batch, {
          signal: controller.signal,
          onCard: options.onCard,
        }),
      ),
    );
  } finally {
    controller.abort();
    options.signal?.removeEventListener("abort", abort);
  }
}
