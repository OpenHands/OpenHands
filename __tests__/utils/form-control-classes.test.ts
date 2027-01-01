import { describe, expect, it } from "vitest";
import {
  composerChipLockedClassName,
  composerChipSelectedClassName,
  formControlBorderClassName,
  formControlButtonClassName,
  formControlFieldClassName,
  formControlShellClassName,
} from "#/utils/form-control-classes";
import { dropdownFilterTriggerClassName } from "#/utils/dropdown-classes";
import { cn } from "#/utils/utils";
import {
  ALL_THEMES,
  colorUtility,
  contrast,
  over,
  surfaceColor,
  utilityColor,
} from "../themes/theme-color-resolver";

describe("formControlClasses", () => {
  it("standardizes fields, shells, and buttons to 36px with rounded-lg", () => {
    expect(formControlFieldClassName).toContain("h-9");
    expect(formControlFieldClassName).toContain("rounded-lg");
    expect(formControlFieldClassName).toContain("bg-base-secondary");

    expect(formControlShellClassName).toContain("h-9");
    expect(formControlShellClassName).toContain("rounded-lg");
    expect(formControlShellClassName).toContain("focus-within:ring-1");

    expect(formControlButtonClassName).toContain("h-9");
    expect(formControlButtonClassName).toContain("rounded-lg");
  });

  it("lets caller validation colors replace the shared resting border", () => {
    expect(cn(formControlBorderClassName, "border-danger")).toBe(
      "border border-danger",
    );
  });

  it("preserves dark focus borders for fields, shells, and filter triggers", () => {
    expect(formControlFieldClassName.split(/\s+/)).toContain(
      "dark:focus:border-contrast/40",
    );
    expect(formControlShellClassName.split(/\s+/)).toContain(
      "dark:focus-within:border-contrast/40",
    );
    expect(dropdownFilterTriggerClassName.split(/\s+/)).toContain(
      "dark:focus-visible:border-contrast/40",
    );
  });
});

describe("below-composer chip states", () => {
  // Chips sit on the page background under the composer.
  const page = (theme: (typeof ALL_THEMES)[number]) =>
    surfaceColor(theme, "--oh-color-base");
  const fill = (
    theme: (typeof ALL_THEMES)[number],
    classList: string,
    variant = "",
  ) =>
    over(
      utilityColor(theme, colorUtility(classList, "bg", variant)),
      page(theme),
    );

  it.each(ALL_THEMES)(
    "%s gives selected chips a visible tint that strengthens on hover",
    (theme) => {
      const rest = contrast(
        fill(theme, composerChipSelectedClassName),
        page(theme),
      );
      const hover = contrast(
        fill(theme, composerChipSelectedClassName, "hover:"),
        page(theme),
      );

      expect(rest).toBeGreaterThan(1.1);
      expect(hover).toBeGreaterThan(rest);
    },
  );

  it.each(ALL_THEMES)(
    "%s keeps selected and locked chip labels readable",
    (theme) => {
      const ink = surfaceColor(theme, "--oh-contrast");
      for (const classList of [
        composerChipSelectedClassName,
        composerChipLockedClassName,
      ]) {
        expect(contrast(ink, fill(theme, classList))).toBeGreaterThanOrEqual(
          4.5,
        );
      }
    },
  );
});
