import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type DragEvent,
} from "react";
import { useTranslation } from "react-i18next";
import { ErrorState } from "#/components/features/automations/error-state";
import { FactoryCardFrame } from "#/components/features/factories/factory-card-frame";
import {
  findFactoryCard,
  SAMPLE_ITEMS,
  SAMPLE_NUMBERS,
  type DropPlace,
  type FactoryCard,
} from "#/components/features/factories/factory-cards";
import { FactoryRunsPerDay } from "#/components/features/factories/factory-runs-per-day";
import { useAutomationRunSummaries } from "#/hooks/query/use-automation-run-summaries";
import { useAutomations } from "#/hooks/query/use-automations";
import type { FactoryLayout } from "#/hooks/use-factory-layout";
import { I18nKey } from "#/i18n/declaration";
import type { AutomationRunSummary } from "#/manifests/automation-insights";
import { isDraftAutomation } from "#/utils/automation-state";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import { cn } from "#/utils/utils";

/** Half the gap between cards, so that the gaps belong to the cards next to them. */
const HALF_GAP_PX = 8;

type DropLine = "left" | "right" | "top" | "bottom";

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
  factoryId,
  layout,
}: {
  factoryId: string;
  layout: FactoryLayout;
}) {
  const { t } = useTranslation("openhands");
  const gridRef = useRef<HTMLUListElement>(null);
  const refocusId = useRef<string | null>(null);
  const [drop, setDrop] = useState<ReturnType<typeof findDrop>>(null);
  const {
    data,
    isLoading,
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
  const runSummaries = [...useAutomationRunSummaries(automations).values()];

  if (isError) {
    return <ErrorState onRetry={() => void refetch()} />;
  }

  const isCounting =
    isLoading || hasNextPage || runSummaries.some((state) => state.isLoading);

  /** Null when any automation's count is unknown: a partial sum would mislead. */
  const sum = (count: (summary: AutomationRunSummary) => number | null) =>
    runSummaries.reduce<number | null>((total, { summary }) => {
      const value = summary && count(summary);
      return total === null || value === null ? null : total + value;
    }, 0);

  const runs = sum((summary) => summary.total);
  const completed = sum((summary) => summary.completedTotal);
  const failed = sum((summary) => summary.failedTotal);
  const successRate =
    completed === null || failed === null || completed + failed === 0
      ? null
      : Math.round((completed / (completed + failed)) * 100);

  const numbers: Record<string, string | undefined> = {
    "builtin:runs": runs?.toLocaleString(),
    "builtin:completed": completed?.toLocaleString(),
    "builtin:failed": failed?.toLocaleString(),
    "builtin:success-rate":
      successRate === null ? undefined : `${successRate}%`,
  };

  const renderBody = (card: FactoryCard) => {
    if (card.kind === "runs-per-day") {
      return (
        <FactoryRunsPerDay
          automations={automations}
          isLoading={isLoading || !!hasNextPage}
        />
      );
    }
    const isSample = card.source === "automation";
    const number = isCounting ? "…" : (numbers[card.id] ?? "—");
    const largest = Math.max(...SAMPLE_ITEMS.map(([, count]) => count));
    return (
      <>
        {card.kind === "list" ? (
          <dl className="flex flex-1 flex-col justify-center gap-4 text-sm">
            {SAMPLE_ITEMS.map(([label, count]) => (
              <div key={label} className="flex flex-wrap justify-between">
                <dt className="text-content">{label}</dt>
                <dd className="text-content">{count}</dd>
                <dd
                  aria-hidden="true"
                  style={
                    {
                      "--share": `${(count / largest) * 100}%`,
                    } as CSSProperties
                  }
                  className="mt-1 h-2 w-full"
                >
                  <span className="block h-full w-(--share) rounded-r bg-info" />
                </dd>
              </div>
            ))}
          </dl>
        ) : (
          <p
            data-testid={`factory-overview-${card.id.split(":")[1]}`}
            className="mt-auto truncate text-3xl font-semibold text-content"
          >
            {isSample ? SAMPLE_NUMBERS[card.id] : number}
          </p>
        )}
        <p className="mt-1 truncate text-xs text-muted">
          {t(
            isSample
              ? I18nKey.FACTORIES$CARD_SAMPLE
              : I18nKey.FACTORIES$OVERVIEW_ALL_TIME,
          )}
        </p>
      </>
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
          if (!layout.draggedId) return;
          event.preventDefault();
          setDrop(findDrop(event));
        }}
        onDragLeave={({ currentTarget, relatedTarget }) => {
          if (!currentTarget.contains(relatedTarget as Node | null)) {
            setDrop(null);
          }
        }}
        onDrop={(event) => {
          if (!layout.draggedId) return;
          event.preventDefault();
          layout.place(layout.draggedId, findDrop(event)?.place ?? null);
          layout.setDraggedId(null);
        }}
        className={cn(
          "grid auto-rows-factory-card grid-cols-1 gap-4 @sm:grid-cols-2 @2xl:grid-cols-4",
          // Room below the last card, to drop one at the end.
          layout.isEditing && "pb-24",
        )}
      >
        {layout.cards.map(({ id, size }) => {
          const card = findFactoryCard(id);
          return card ? (
            <FactoryCardFrame
              key={id}
              card={card}
              size={size}
              layout={layout}
              dropLine={
                layout.draggedId && drop?.place.id === id ? drop.line : null
              }
              onMoveWithKeyboard={(cardId, step) => {
                refocusId.current = cardId;
                layout.move(cardId, step);
              }}
            >
              {renderBody(card)}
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
