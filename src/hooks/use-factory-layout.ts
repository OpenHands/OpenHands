import { useMemo, useState } from "react";
import {
  addCard,
  defaultLayoutFor,
  layoutFromPlacements,
  moveCard,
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

/** What is being dragged: a card from the picker, which adds a placement, or a placement on the page. */
export type Dragged =
  { kind: "card"; cardId: string } | { kind: "placement"; placementId: string };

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
  const [dragged, setDragged] = useState<Dragged | null>(null);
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
    dragged,
    setDragged,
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
    /** One more placement of a card, next to another placement or at the end. */
    add: (cardId: string, place: DropPlace | null) =>
      change(addCard(cards, cardId, place, cardsCatalog)),
    /** Moves a placement next to another one, or to the end. */
    place: (placementId: string, place: DropPlace | null) =>
      change(moveCard(cards, placementId, place)),
    /** One place earlier (-1) or later (1). */
    move: (placementId: string, step: -1 | 1) => {
      const neighbour =
        cards[
          cards.findIndex((card) => card.placementId === placementId) + step
        ];
      if (!neighbour) return;
      change(
        moveCard(cards, placementId, {
          id: neighbour.placementId,
          position: step < 0 ? "before" : "after",
        }),
      );
    },
    remove: (placementId: string) =>
      change(cards.filter((card) => card.placementId !== placementId)),
    resize: (placementId: string, size: CardSize) =>
      change(
        cards.map((card) =>
          card.placementId === placementId ? { ...card, size } : card,
        ),
      ),
    resetView: (placementId: string) =>
      change(
        cards.map((card) =>
          card.placementId === placementId
            ? { id: card.id, placementId: card.placementId, size: card.size }
            : card,
        ),
      ),
    /** Sets one view option. Undefined goes back to the declared default. */
    setView: <K extends keyof NonNullable<PlacedCard["view"]>>(
      placementId: string,
      option: K,
      value: MetricCardView[K] | undefined,
    ) =>
      change(
        cards.map((card) => {
          if (card.placementId !== placementId) return card;
          const { [option]: _, ...rest } = card.view ?? {};
          const view =
            value === undefined ? rest : { ...rest, [option]: value };
          return Object.keys(view).length
            ? { ...card, view }
            : { id: card.id, placementId: card.placementId, size: card.size };
        }),
      ),
  };
}

export type FactoryLayout = ReturnType<typeof useFactoryLayout>;
