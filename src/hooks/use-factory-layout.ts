import { useMemo, useState } from "react";
import {
  addCard,
  cardOptionChanges,
  defaultLayoutFor,
  layoutChanges,
  layoutFromPlacements,
  moveCard,
  placementsFor,
  withCardOptions,
  type CardSize,
  type FactoryCard,
  type DropPlace,
  type PlacedCard,
} from "#/components/features/factories/factory-cards";
import {
  useFactoryCardOptions,
  useFactoryPage,
  useFactoryPageCardDisplaySupported,
  useFactoryPageCardOptionsSupported,
  useFactoryPageSampleCardsSupported,
  useSaveFactoryCardOptions,
  useSaveFactoryPage,
} from "#/hooks/query/use-factories";
import { getErrorStatus } from "#/hooks/query/use-settings";
import type {
  FactoryCardOptionsEntry,
  FactoryPage,
  FactoryPagePlacement,
} from "#/types/automation";
import type { ViewChanges } from "#/components/features/factories/factory-card-options";

/** What is being dragged: a card from the picker, which adds a placement, or a placement on the page. */
export type Dragged =
  { kind: "card"; cardId: string } | { kind: "placement"; placementId: string };

const NO_ERRORS: ReadonlyMap<string, unknown> = new Map();
const NO_OPTIONS: readonly FactoryCardOptionsEntry[] = [];

interface Draft {
  factoryId: string;
  /** Null stands for the default layout, which is not the same as an empty page. */
  cards: PlacedCard[] | null;
  /** The page version the changes started from, so a save cannot undo a later one. */
  version: number;
  /** The saved layout the changes started from. Null: nobody had arranged the page. */
  base: FactoryPagePlacement[] | null;
  /** The saved card options the changes started from, so a save sends only this edit's changes. */
  baseOptions: readonly FactoryCardOptionsEntry[];
}

/**
 * The cards on a factory's Overview, and the changes to them until they are saved.
 *
 * The automation service keeps the layout, so everyone sees the same page: the
 * cards, their order and their sizes. On a service that saves card options,
 * each placement's options (title, footer, window...) are saved on their own,
 * after the layout, so two people editing different cards never conflict.
 * On an older service the layout also keeps titles and footers when it can,
 * and the other options last only until the changes are saved or cancelled.
 * Sample cards are saved only by a service that lists `factoryPageSampleCards`;
 * for an older one they are left out of every request.
 */
export function useFactoryLayout(
  factoryId: string,
  cardsCatalog: readonly FactoryCard[],
  { enabled = true } = {},
) {
  const page = useFactoryPage(factoryId, { enabled });
  const savePage = useSaveFactoryPage();
  const saveOptions = useSaveFactoryCardOptions();
  const savesDisplay = useFactoryPageCardDisplaySupported();
  const savesSamples = useFactoryPageSampleCardsSupported();
  const { isSupported: savesOptions } = useFactoryPageCardOptionsSupported();
  const cardOptions = useFactoryCardOptions(factoryId, {
    enabled: enabled && savesOptions,
  });
  const savedPlacements = page.data?.cards;
  const savedEntries = savesOptions ? cardOptions.data?.options : undefined;
  const saved = useMemo(() => {
    const layout = savedPlacements
      ? layoutFromPlacements(savedPlacements, cardsCatalog)
      : null;
    if (!savedEntries) return layout;
    // A page nobody arranged still has the options saved for its cards.
    return withCardOptions(
      layout ?? defaultLayoutFor(cardsCatalog),
      savedEntries,
    );
  }, [cardsCatalog, savedEntries, savedPlacements]);
  const [anyDraft, setDraft] = useState<Draft | null>(null);
  const [dragged, setDragged] = useState<Dragged | null>(null);
  const [anyOptionErrors, setOptionErrors] = useState<{
    factoryId: string;
    errors: ReadonlyMap<string, unknown>;
  } | null>(null);
  const draft = anyDraft?.factoryId === factoryId ? anyDraft : null;
  const optionErrors =
    anyOptionErrors?.factoryId === factoryId
      ? anyOptionErrors.errors
      : NO_ERRORS;
  const cards = (draft ? draft.cards : saved) ?? defaultLayoutFor(cardsCatalog);
  const version = draft?.version ?? page.data?.version ?? 0;
  const base = draft ? draft.base : (page.data?.cards ?? null);
  const baseOptions = draft
    ? draft.baseOptions
    : (cardOptions.data?.options ?? NO_OPTIONS);
  const optionsPending =
    savesOptions && cardOptions.data === undefined && !cardOptions.isError;

  const change = (next: PlacedCard[] | null) =>
    setDraft({ factoryId, cards: next, version, base, baseOptions });

  const clearOptionError = (placementId: string) => {
    if (!optionErrors.has(placementId)) return;
    const errors = new Map(optionErrors);
    errors.delete(placementId);
    setOptionErrors({ factoryId, errors });
  };

  const stopEditing = () => {
    savePage.reset();
    setOptionErrors(null);
    setDraft(null);
  };

  /** After a save, the draft goes, unless something was not saved or changed while it was on its way. */
  const settle = (
    startedFrom: Draft,
    layoutPage: FactoryPage | null,
    keepEditing: boolean,
    savedOptions = startedFrom.baseOptions,
  ) =>
    setDraft((latest) => {
      if (latest === startedFrom && !keepEditing) return null;
      if (latest?.factoryId !== factoryId) return latest;
      // A change made while the save was on its way, or one that was not
      // saved, stays on top of what was saved.
      return {
        ...latest,
        ...(layoutPage && {
          version: layoutPage.version,
          base: layoutPage.cards,
        }),
        baseOptions: savedOptions,
      };
    });

  const saveWithCardOptions = async (
    startedFrom: Draft,
    onError: (error: unknown) => void,
  ) => {
    // Compared with the layout the edit started from: a layout someone else
    // saved since then is not this edit's change, and is not overwritten.
    const savedLayout = startedFrom.base;
    const defaults = defaultLayoutFor(cardsCatalog);
    let layoutPage: FactoryPage | null = null;
    let layoutFailed = false;
    if (
      layoutChanges(startedFrom.cards, savedLayout, cardsCatalog, {
        savesSamples,
      })
    ) {
      try {
        layoutPage = await savePage.mutateAsync({
          factoryId,
          cards:
            startedFrom.cards &&
            placementsFor(startedFrom.cards, { savesSamples }),
          version: startedFrom.version,
        });
      } catch (error) {
        layoutFailed = true;
        if (getErrorStatus(error) !== 409) onError(error);
      }
    } else {
      // Nothing to write to the layout, so a save over someone else's
      // layout change cannot be refused.
      savePage.reset();
    }
    // Options of a placement the saved layout does not have yet would be
    // refused, so they wait until its layout is saved.
    const onSavedLayout = new Set(
      (layoutFailed
        ? savedLayout
          ? layoutFromPlacements(savedLayout, cardsCatalog)
          : defaults
        : (startedFrom.cards ?? defaults)
      ).map(({ id, placementId }) => `${id}\n${placementId}`),
    );
    const changes = cardOptionChanges(
      (startedFrom.cards ?? defaults).filter(({ id, placementId }) =>
        onSavedLayout.has(`${id}\n${placementId}`),
      ),
      startedFrom.baseOptions,
      { savesSamples },
    );
    const results = changes.length
      ? await saveOptions.mutateAsync({ factoryId, changes })
      : [];
    const failed = results.flatMap((result) =>
      result.ok ? [] : [[result.placementId, result.error] as const],
    );
    const written = results.flatMap((result) => (result.ok ? [result] : []));
    const savedOptions = [
      ...startedFrom.baseOptions.filter(
        ({ placement_id: placementId }) =>
          !written.some((result) => result.placementId === placementId),
      ),
      ...written.flatMap(({ entry }) => (entry ? [entry] : [])),
    ];
    setOptionErrors({ factoryId, errors: new Map(failed) });
    // Show the layout saved now: someone else may have changed it, and a
    // service that shows options in the layout's `view` changed it with them.
    if ((!layoutPage && !layoutFailed) || written.length > 0) {
      void page.refetch();
    }
    settle(
      startedFrom,
      layoutPage,
      layoutFailed || failed.length > 0,
      savedOptions,
    );
  };

  return {
    cards,
    isLoading: page.isLoading || (page.data !== undefined && optionsPending),
    /** A service from before factory pages (404) is no error: it has the default cards. */
    isError:
      (page.isError &&
        page.data === undefined &&
        getErrorStatus(page.error) !== 404) ||
      (page.data !== undefined &&
        savesOptions &&
        cardOptions.isError &&
        cardOptions.data === undefined),
    retry: () => {
      void page.refetch();
      if (savesOptions) void cardOptions.refetch();
    },
    /** Only a page the service answered for can be saved, with its card options when they are saved. */
    canEdit:
      page.data !== undefined &&
      (!savesOptions || cardOptions.data !== undefined),
    /** Card options are saved for each placement, apart from the layout. */
    savesCardOptions: savesOptions,
    /** Sample cards are saved with the page, not dropped from it. */
    savesSamples,
    isEditing: draft !== null,
    isSaving: savePage.isPending || saveOptions.isPending,
    /** Why a placement's options were not saved, by placement id. */
    optionErrors,
    /** Without card options, Save also keeps each card's title and footer, not only its size. */
    savesDisplay,
    /** Someone else saved the page after these changes started. */
    hasConflict: draft !== null && getErrorStatus(savePage.error) === 409,
    dragged,
    setDragged,
    edit: () => {
      // A save that was refused on another factory says nothing about this one.
      savePage.reset();
      setOptionErrors(null);
      // With saved options, an unarranged page is edited as its default cards
      // with their options; a save leaves the layout alone if it is unchanged.
      change(savesOptions ? (saved ?? defaultLayoutFor(cardsCatalog)) : saved);
    },
    cancel: stopEditing,
    /**
     * `onError` gets every layout failure but a conflict, which `hasConflict`
     * reports. A card whose options were not saved is in `optionErrors`.
     */
    save: (onError: (error: unknown) => void) => {
      if (!draft) return;
      if (savesOptions) {
        void saveWithCardOptions(draft, onError);
        return;
      }
      savePage.mutate(
        {
          factoryId,
          cards:
            draft.cards &&
            placementsFor(draft.cards, {
              display: savesDisplay,
              savesSamples,
            }),
          version: draft.version,
        },
        {
          onSuccess: (layoutPage) => settle(draft, layoutPage, false),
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
    resetView: (placementId: string) => {
      clearOptionError(placementId);
      change(
        cards.map((card) =>
          card.placementId === placementId
            ? { id: card.id, placementId: card.placementId, size: card.size }
            : card,
        ),
      );
    },
    /**
     * Sets view options, in one change so that options chosen together are
     * saved together. Undefined goes back to the declared default.
     */
    setView: (placementId: string, changes: ViewChanges) => {
      clearOptionError(placementId);
      change(
        cards.map((card) => {
          if (card.placementId !== placementId) return card;
          const view: NonNullable<PlacedCard["view"]> = { ...card.view };
          for (const [option, value] of Object.entries(changes)) {
            if (value === undefined) {
              delete view[option as keyof typeof view];
            } else {
              Object.assign(view, { [option]: value });
            }
          }
          return Object.keys(view).length
            ? { ...card, view }
            : { id: card.id, placementId: card.placementId, size: card.size };
        }),
      );
    },
  };
}

export type FactoryLayout = ReturnType<typeof useFactoryLayout>;
