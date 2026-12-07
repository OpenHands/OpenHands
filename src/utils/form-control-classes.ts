import { cn } from "#/utils/utils";

/** 36px control height — shared by fields, dropdowns, and buttons. */
export const formControlHeightClassName = "h-9 min-h-9";

export const formControlRadiusClassName = "rounded-lg";

/** Interactive boundary for fields, triggers, and outlined buttons (3:1 target). */
export const formControlBorderClassName = "border border-control";

export const formControlSurfaceClassName = "bg-base-secondary";

/** Shared transition duration for form controls and chrome buttons. */
export const formControlTransitionDurationClassName = "duration-75";

export const formControlHeroUiTransitionDurationClassName = "!duration-75";

export const formControlMotionReduceClassName = "motion-reduce:transition-none";

/** Shell properties that animate on hover/focus; foreground color snaps instantly. */
export const formControlTransitionPropertiesClassName =
  "transition-control-shell";

/** Animate shell chrome on hover/focus; foreground color snaps instantly. */
export const formControlTransitionClassName = cn(
  formControlTransitionPropertiesClassName,
  formControlTransitionDurationClassName,
  formControlMotionReduceClassName,
);

/** HeroUI input wrappers ship `transition-colors`; override so caret/text hover is instant. */
export const formControlHeroUiWrapperTransitionClassName = cn(
  "!transition-control-shell",
  formControlHeroUiTransitionDurationClassName,
  formControlMotionReduceClassName,
);

/** Transform-only transitions (e.g. combobox carets). */
export const formControlTransformTransitionClassName = cn(
  "transition-control-transform",
  formControlTransitionDurationClassName,
  formControlMotionReduceClassName,
);

/** Muted icon/pill controls: instant foreground, fading shell on hover. */
export const formControlMutedHoverClassName =
  "hover:text-contrast hover:bg-contrast/10";

/** Ghost-until-hover pill triggers in the chat input actions row (h-7 / 28px). */
export const chatInputPillButtonClassName = cn(
  "inline-flex h-7 items-center gap-1.5 rounded-pill border border-transparent bg-transparent px-2",
  "text-xs font-normal leading-5 text-foreground whitespace-nowrap min-w-0 cursor-pointer",
  "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60",
  formControlTransitionClassName,
  "hover:border-border-subtle hover:bg-contrast/10 hover:text-contrast",
);

/** Open/active focus state for inside-composer pill triggers. */
export const chatInputPillOpenClassName =
  "border-focus/50 bg-contrast/10 text-contrast";

/** Locked read-only state for inside-composer pills (quiet ghost, non-interactive). */
export const chatInputPillLockedClassName = cn(
  "inline-flex h-7 items-center gap-1.5 rounded-pill border border-transparent bg-transparent px-2",
  "text-xs font-normal leading-5 text-text-secondary opacity-65 whitespace-nowrap min-w-0 cursor-default",
);

/** Circular icon triggers in the chat input actions row. */
export const chatInputIconButtonClassName = cn(
  "flex items-center justify-center rounded-full text-muted cursor-pointer",
  "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60",
  formControlTransitionClassName,
  formControlMutedHoverClassName,
);

/*
 * Below-composer Focus-Forward (#5) chips (24px / h-6). Each state reads its
 * own `--oh-chip-*` token (tailwind.css, overridden per color theme), so every
 * workspace, environment, plugins, repository, and branch chip shares one
 * grammar:
 *
 *   selected   — tinted fill, borderless (a chosen value, pre-start)
 *   unselected — transparent, subtle outline (empty / call to action)
 *   open       — add to selected/unselected while the chip's popover is open
 *   locked     — muted fill, subtle outline, faded (read-only in an active chat)
 *   disabled   — transparent, subtle outline, strongly faded (unavailable)
 */
const composerChipBaseClassName = cn(
  "inline-flex h-6 items-center gap-1.5 rounded-pill border px-2.5",
  "text-xs leading-5 whitespace-nowrap min-w-0",
  "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60",
  formControlTransitionClassName,
);

export const composerChipSelectedClassName = cn(
  composerChipBaseClassName,
  "border-transparent bg-chip-selected font-medium text-contrast cursor-pointer",
  "hover:bg-chip-selected-hover",
);

export const composerChipUnselectedClassName = cn(
  composerChipBaseClassName,
  "border-chip-border bg-transparent font-normal text-muted cursor-pointer",
  "hover:border-chip-border-hover hover:bg-chip-quiet-hover hover:text-contrast",
);

export const composerChipOpenClassName =
  "border-chip-open-border text-contrast";

export const composerChipLockedClassName = cn(
  composerChipBaseClassName,
  "border-chip-border bg-chip-locked font-normal text-contrast opacity-80 cursor-default",
);

/** A locked chip that still links out (e.g. to the repository or branch). */
export const composerChipLockedLinkClassName = cn(
  composerChipLockedClassName,
  "cursor-pointer hover:border-chip-border-hover hover:opacity-100",
);

export const composerChipDisabledClassName = cn(
  composerChipBaseClassName,
  "border-chip-border bg-transparent font-normal text-muted opacity-45 cursor-not-allowed",
);

export const formControlFocusClassName =
  "focus:border-contrast/40 dark:focus:border-contrast/40 focus:ring-1 focus:ring-contrast/20 focus:outline-none";

export const formControlFocusWithinClassName =
  "focus-within:border-contrast/40 dark:focus-within:border-contrast/40 focus-within:ring-1 focus-within:ring-contrast/20";

export const formControlDisabledClassName =
  "disabled:cursor-not-allowed disabled:opacity-60";

/** Native text inputs and HeroUI Autocomplete wrappers. */
export const formControlFieldClassName = cn(
  formControlHeightClassName,
  formControlRadiusClassName,
  formControlBorderClassName,
  formControlSurfaceClassName,
  formControlTransitionClassName,
  formControlFocusClassName,
  formControlDisabledClassName,
  "w-full min-w-0 px-3 text-sm text-contrast placeholder:text-tertiary-alt",
);

/** Settings screens keep italic placeholders on form controls. */
export const formControlSettingsFieldClassName = cn(
  formControlFieldClassName,
  "placeholder:italic",
  formControlHeroUiWrapperTransitionClassName,
);

/** Multiline fields share border/radius/focus styling without a fixed height. */
export const formControlMultilineFieldClassName = cn(
  formControlRadiusClassName,
  formControlBorderClassName,
  formControlSurfaceClassName,
  formControlTransitionClassName,
  formControlFocusClassName,
  formControlDisabledClassName,
  "w-full min-w-0 px-3 py-2 text-sm text-contrast placeholder:text-tertiary-alt",
);

/** Combobox / search shell (icon + input), e.g. skills toolbar. */
export const formControlShellClassName = cn(
  formControlHeightClassName,
  "relative flex min-w-0 items-center",
  formControlRadiusClassName,
  formControlBorderClassName,
  formControlSurfaceClassName,
  formControlTransitionClassName,
  formControlFocusWithinClassName,
);

/** Borderless input nested inside {@link formControlShellClassName}. */
export const formControlInlineInputClassName = cn(
  "min-w-0 flex-1 border-0 bg-transparent px-3 text-sm outline-none",
  "placeholder:text-tertiary-alt",
  "[&::-webkit-search-cancel-button]:hidden",
);

/** Primary/secondary/danger action buttons. */
export const formControlButtonClassName = cn(
  formControlHeightClassName,
  "inline-flex w-fit cursor-pointer items-center justify-center gap-2 px-3",
  formControlRadiusClassName,
  formControlTransitionClassName,
  "text-sm font-normal disabled:cursor-not-allowed disabled:opacity-30",
);

/** Helper text under a left-aligned {@link SettingsSwitch} (40px track + gap-2). */
export const formControlSwitchDescriptionClassName = "pl-12";

/** Outlined back navigation control with tertiary hover fill (settings sub-pages, detail views). */
export const formControlBackNavButtonClassName = cn(
  formControlHeightClassName,
  "inline-flex items-center gap-2 self-start px-2",
  formControlRadiusClassName,
  formControlBorderClassName,
  "text-sm font-normal leading-5 text-muted cursor-pointer",
  formControlTransitionClassName,
  "hover:bg-tertiary hover:text-contrast",
);
