import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
} from "react";
import { useTranslation } from "react-i18next";
import { isSampleCardId } from "#/api/factory-cards/fixtures";
import { ErrorState } from "#/components/features/automations/error-state";
import { FactoryConversationsCard } from "#/components/features/factories/conversations-card";
import { FactoryCardFrame } from "#/components/features/factories/factory-card-frame";
import { builtinRunReads } from "#/components/features/factories/builtin-run-reads";
import {
  readRequest,
  resolveCardView,
  resolveTableCardView,
} from "#/components/features/factories/factory-card-options";
import {
  findFactoryCard,
  type CardSize,
  type DropPlace,
  type FactoryCard,
  type MetricFactoryCard,
  type PlacedCard,
  type TableFactoryCard,
} from "#/components/features/factories/factory-cards";
import {
  MetricCard,
  type MetricCardState,
} from "#/components/features/factories/metric-card/metric-card";
import { TableMetricCard } from "#/components/features/factories/metric-card/table-metric-card";
import { useFactoryCardReads } from "#/hooks/query/use-factory-card-reads";
import { FactoryRunsPerDay } from "#/components/features/factories/factory-runs-per-day";
import { useAutomationRunSummaries } from "#/hooks/query/use-automation-run-summaries";
import { useAutomations } from "#/hooks/query/use-automations";
import type { FactoryLayout } from "#/hooks/use-factory-layout";
import type {
  MetricCardReadRequest,
  MetricCardView,
  TableCardView,
} from "#/types/factory-cards";
import { I18nKey } from "#/i18n/declaration";
import { isDraftAutomation } from "#/utils/automation-state";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import { cn } from "#/utils/utils";

/** Half the gap between cards, so that the gaps belong to the cards next to them. */
const HALF_GAP_PX = 8;

type DropLine = "left" | "right" | "top" | "bottom";

type PlacedMetricLikeCard =
  | {
      kind: "metric";
      card: MetricFactoryCard;
      placementId: string;
      view: MetricCardView;
    }
  | {
      kind: "table";
      card: TableFactoryCard;
      placementId: string;
      view: TableCardView;
    };

/** Where a card dropped at the pointer lands: next to the card there, or after the last one. */
function findDrop(
  event: DragEvent<HTMLElement>,
): { place: DropPlace; line: DropLine } | null {
  const grid = event.currentTarget;
  const frames = [...grid.querySelectorAll<HTMLElement>("[data-card]")];
  const isFullRow = (frame: HTMLElement) =>
    frame.offsetWidth > grid.clientWidth * 0.9;
  const at = (frame: HTMLElement, isBefore: boolean) => {
    const [before, after] = isFullRow(frame)
      ? (["top", "bottom"] as const)
      : (["left", "right"] as const);
    return {
      place: {
        id: frame.dataset.card ?? "",
        position: isBefore ? ("before" as const) : ("after" as const),
      },
      line: isBefore ? before : after,
    };
  };

  for (const frame of frames) {
    const rect = frame.getBoundingClientRect();
    if (
      event.clientX >= rect.left - HALF_GAP_PX &&
      event.clientX <= rect.right + HALF_GAP_PX &&
      event.clientY >= rect.top - HALF_GAP_PX &&
      event.clientY <= rect.bottom + HALF_GAP_PX
    ) {
      return at(
        frame,
        isFullRow(frame)
          ? event.clientY < rect.top + rect.height / 2
          : event.clientX < rect.left + rect.width / 2,
      );
    }
  }
  const last = frames.at(-1);
  return last ? at(last, false) : null;
}

/** The cards of a factory's Overview, in the order and sizes of its layout. */
export function FactoryRunOverview({
  cardsCatalog,
  factoryId,
  layout,
}: {
  cardsCatalog: readonly FactoryCard[];
  factoryId: string;
  layout: FactoryLayout;
}) {
  const { t } = useTranslation("openhands");
  const gridRef = useRef<HTMLUListElement>(null);
  const refocusId = useRef<string | null>(null);
  const [drop, setDrop] = useState<ReturnType<typeof findDrop>>(null);
  const {
    data,
    isPending,
    isPlaceholderData,
    isError,
    refetch,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
  } = useAutomations({ factoryId });

  // The cards add up every automation, so every page is loaded.
  useEffect(() => {
    if (hasNextPage && !isFetchingNextPage && !isError) void fetchNextPage();
  }, [hasNextPage, isFetchingNextPage, isError, fetchNextPage]);

  // A card moved with the arrow keys keeps the focus, so it can be moved again.
  useLayoutEffect(() => {
    if (!refocusId.current) return;
    gridRef.current
      ?.querySelector<HTMLElement>(`[data-card-handle="${refocusId.current}"]`)
      ?.focus();
    refocusId.current = null;
  }, [layout.cards]);

  const automations = useMemo(
    () =>
      (data?.automations ?? []).filter(
        (automation) => !isDraftAutomation(automation),
      ),
    [data?.automations],
  );
  const automationIds = useMemo(
    () => automations.map((automation) => automation.id),
    [automations],
  );
  const runSummaries = [...useAutomationRunSummaries(automations).values()];
  const cardTitle = (card: FactoryCard, entry: PlacedCard) =>
    entry.view?.title ??
    ("key" in card.title ? t(card.title.key) : card.title.text);
  const placed = useMemo<PlacedMetricLikeCard[]>(
    () =>
      layout.cards.flatMap(
        ({ id, placementId, size, view }): PlacedMetricLikeCard[] => {
          const card = findFactoryCard(id, cardsCatalog);
          if (card?.kind === "metric") {
            return [
              {
                kind: "metric",
                card,
                placementId,
                view: resolveCardView(card, size, view),
              },
            ];
          }
          if (card?.kind === "table") {
            return [
              {
                kind: "table",
                card,
                placementId,
                view: resolveTableCardView(card.declaration, size, view),
              },
            ];
          }
          return [];
        },
      ),
    [cardsCatalog, layout.cards],
  );
  const { savesCardOptions } = layout;
  const requests = useMemo<MetricCardReadRequest[]>(
    () =>
      placed
        .filter(({ card }) => card.source === "automation")
        .map(({ card, placementId, view }) =>
          readRequest(card.declaration, view, placementId, {
            savesCardOptions,
          }),
        ),
    [placed, savesCardOptions],
  );
  const cardReads = useFactoryCardReads(factoryId, requests);

  // A failed refresh keeps the loaded numbers.
  if (isError && (!data || hasNextPage)) {
    return <ErrorState onRetry={() => void refetch()} />;
  }

  // Pending covers a load that waits for the network, and placeholder data is
  // the previous factory's list: neither has this factory's numbers.
  const isListLoading = isPending || isPlaceholderData || hasNextPage;
  const isCounting =
    isListLoading || runSummaries.some((state) => state.isLoading);
  const runReads = builtinRunReads(runSummaries);

  const stateOf = (
    card: MetricFactoryCard | TableFactoryCard,
    placementId: string,
  ): MetricCardState => {
    if (card.source === "builtin") {
      const read = runReads.get(card.id);
      return isCounting || !read
        ? { status: "loading" }
        : { status: "read", read };
    }
    const read = cardReads.reads.get(placementId);
    if (read) return { status: "read", read };
    if (cardReads.isError) {
      return {
        status: "read",
        read: {
          cardId: card.id,
          placementId,
          asOf: new Date().toISOString(),
          error: { code: "read_failed", message: "" },
        },
      };
    }
    return { status: "loading" };
  };

  const renderBody = (
    card: FactoryCard,
    placementId: string,
    title: string,
    size: CardSize,
  ) => {
    if (card.kind === "runs-per-day") {
      return (
        <FactoryRunsPerDay
          automations={automations}
          isLoading={isListLoading}
        />
      );
    }
    if (card.kind === "conversations") {
      return (
        <FactoryConversationsCard
          factoryId={factoryId}
          automationIds={automationIds}
          isAutomationsLoading={isListLoading}
          size={size}
          testId={`factory-card-value-${placementId}`}
        />
      );
    }
    const entry = placed.find(
      (candidate) => candidate.placementId === placementId,
    );
    if (!entry) return null;
    if (entry.kind === "table") {
      return (
        <TableMetricCard
          declaration={entry.card.declaration}
          size={entry.view.size}
          title={title}
          state={stateOf(card as TableFactoryCard, placementId)}
          testId={`factory-card-value-${placementId}`}
        />
      );
    }
    return (
      <MetricCard
        declaration={entry.card.declaration}
        view={entry.view}
        title={title}
        state={stateOf(card, placementId)}
        isSample={isSampleCardId(card.id)}
        testId={
          card.source === "builtin"
            ? `factory-overview-${card.id.split(":")[1]}`
            : `factory-card-value-${placementId}`
        }
      />
    );
  };

  if (layout.cards.length === 0 && !layout.isEditing) {
    return (
      <p
        data-testid="factory-overview-empty"
        className={extensionModuleEmptyStateClassName}
      >
        {t(I18nKey.FACTORIES$OVERVIEW_EMPTY)}
      </p>
    );
  }

  return (
    <div className="@container">
      <ul
        ref={gridRef}
        data-testid="factory-overview-grid"
        onDragOver={(event) => {
          if (!layout.dragged) return;
          event.preventDefault();
          setDrop(findDrop(event));
        }}
        onDragLeave={({ currentTarget, relatedTarget }) => {
          if (!currentTarget.contains(relatedTarget as Node | null)) {
            setDrop(null);
          }
        }}
        onDrop={(event) => {
          const { dragged } = layout;
          if (!dragged) return;
          event.preventDefault();
          const place = findDrop(event)?.place ?? null;
          if (dragged.kind === "card") layout.add(dragged.cardId, place);
          else layout.place(dragged.placementId, place);
          layout.setDragged(null);
        }}
        className={cn(
          "grid auto-rows-factory-card grid-cols-1 gap-4 @sm:grid-cols-2 @2xl:grid-cols-4",
          // Room below the last card, to drop one at the end.
          layout.isEditing && "pb-24",
        )}
      >
        {layout.cards.map((entry) => {
          const card = findFactoryCard(entry.id, cardsCatalog);
          const { placementId } = entry;
          return card ? (
            <FactoryCardFrame
              key={placementId}
              card={card}
              placed={entry}
              title={cardTitle(card, entry)}
              layout={layout}
              dropLine={
                layout.dragged && drop?.place.id === placementId
                  ? drop.line
                  : null
              }
              onMoveWithKeyboard={(id, step) => {
                refocusId.current = id;
                layout.move(id, step);
              }}
            >
              {renderBody(
                card,
                placementId,
                cardTitle(card, entry),
                entry.size,
              )}
            </FactoryCardFrame>
          ) : null;
        })}
        {layout.cards.length === 0 ? (
          <li className="col-span-full flex items-center justify-center rounded-xl border border-dashed border-border text-sm text-muted">
            {t(I18nKey.FACTORIES$DROP_FIRST_CARD)}
          </li>
        ) : null}
      </ul>
    </div>
  );
}
