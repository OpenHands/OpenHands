import { useMemo, useState } from "react";
import {
  defaultLayoutFor,
  layoutFromPlacements,
  placeCard,
  placementsFor,
  type CardSize,
  type FactoryCard,
  type DropPlace,
  type PlacedCard,
} from "#/components/features/factories/factory-cards";
import {
  useFactoryPage,
  useFactoryPageCardDisplaySupported,
  useSaveFactoryPage,
} from "#/hooks/query/use-factories";
import { getErrorStatus } from "#/hooks/query/use-settings";
import type { MetricCardView } from "#/types/factory-cards";

interface Draft {
  factoryId: string;
  /** Null stands for the default layout, which is not the same as an empty page. */
  cards: PlacedCard[] | null;
  /** The page version the changes started from, so a save cannot undo a later one. */
  version: number;
}

/**
 * The cards on a factory's Overview, and the changes to them until they are saved.
 *
 * The automation service keeps the layout, so everyone sees the same page. It
 * keeps the cards, their order, their sizes and, on a service that saves
 * them, their titles and footers: the other view options and sample cards last
 * only until the changes are saved or cancelled.
 */
export function useFactoryLayout(
  factoryId: string,
  cardsCatalog: readonly FactoryCard[],
  { enabled = true } = {},
) {
  const page = useFactoryPage(factoryId, { enabled });
  const savePage = useSaveFactoryPage();
  const savesDisplay = useFactoryPageCardDisplaySupported();
  const savedPlacements = page.data?.cards;
  const saved = useMemo(
    () =>
      savedPlacements
        ? layoutFromPlacements(savedPlacements, cardsCatalog)
        : null,
    [cardsCatalog, savedPlacements],
  );
  const [anyDraft, setDraft] = useState<Draft | null>(null);
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const draft = anyDraft?.factoryId === factoryId ? anyDraft : null;
  const cards = (draft ? draft.cards : saved) ?? defaultLayoutFor(cardsCatalog);
  const version = draft?.version ?? page.data?.version ?? 0;

  const change = (next: PlacedCard[] | null) =>
    setDraft({ factoryId, cards: next, version });

  const stopEditing = () => {
    savePage.reset();
    setDraft(null);
  };

  return {
    cards,
    isLoading: page.isLoading,
    /** A service from before factory pages (404) is no error: it has the default cards. */
    isError:
      page.isError &&
      page.data === undefined &&
      getErrorStatus(page.error) !== 404,
    retry: () => void page.refetch(),
    /** Only a page the service answered for can be saved. */
    canEdit: page.data !== undefined,
    isEditing: draft !== null,
    /** Save also keeps each card's title and footer, not only its size. */
    savesDisplay,
    isSaving: savePage.isPending,
    /** Someone else saved the page after these changes started. */
    hasConflict: draft !== null && getErrorStatus(savePage.error) === 409,
    draggedId,
    setDraggedId,
    edit: () => {
      // A save that was refused on another factory says nothing about this one.
      savePage.reset();
      change(saved);
    },
    cancel: stopEditing,
    /** `onError` gets every failure but a conflict, which `hasConflict` reports. */
    save: (onError: (error: unknown) => void) => {
      if (!draft) return;
      savePage.mutate(
        {
          factoryId,
          cards:
            draft.cards &&
            placementsFor(draft.cards, { display: savesDisplay }),
          version: draft.version,
        },
        {
          onSuccess: (page) =>
            setDraft((latest) => {
              if (latest === draft) return null;
              // A change made while the save was on its way stays, on top of
              // the page that was saved.
              return latest?.factoryId === factoryId
                ? { ...latest, version: page.version }
                : latest;
            }),
          onError: (error) => {
            if (getErrorStatus(error) !== 409) onError(error);
          },
        },
      );
    },
    /** Drops the changes and loads what the other person saved. */
    loadLatest: () => {
      stopEditing();
      void page.refetch();
    },
    reset: () => change(null),
    place: (id: string, place: DropPlace | null) =>
      change(placeCard(cards, id, place, cardsCatalog)),
    /** One place earlier (-1) or later (1). */
    move: (id: string, step: -1 | 1) => {
      const neighbour = cards[cards.findIndex((card) => card.id === id) + step];
      if (!neighbour) return;
      change(
        placeCard(
          cards,
          id,
          {
            id: neighbour.id,
            position: step < 0 ? "before" : "after",
          },
          cardsCatalog,
        ),
      );
    },
    remove: (id: string) => change(cards.filter((card) => card.id !== id)),
    resize: (id: string, size: CardSize) =>
      change(cards.map((card) => (card.id === id ? { ...card, size } : card))),
    resetView: (id: string) =>
      change(
        cards.map((card) =>
          card.id === id ? { id: card.id, size: card.size } : card,
        ),
      ),
    /** Sets one view option. Undefined goes back to the declared default. */
    setView: <K extends keyof NonNullable<PlacedCard["view"]>>(
      id: string,
      option: K,
      value: MetricCardView[K] | undefined,
    ) =>
      change(
        cards.map((card) => {
          if (card.id !== id) return card;
          const { [option]: _, ...rest } = card.view ?? {};
          const view =
            value === undefined ? rest : { ...rest, [option]: value };
          return Object.keys(view).length
            ? { ...card, view }
            : { id: card.id, size: card.size };
        }),
      ),
  };
}

export type FactoryLayout = ReturnType<typeof useFactoryLayout>;
