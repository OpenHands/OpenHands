import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import { cn } from "#/utils/utils";

let css: string;
const fixedFontSizes = [
  ["text-2xs", "11px"],
  ["text-3xs", "10px"],
  ["text-4xs", "9px"],
  ["text-xs-plus", "13px"],
  ["text-sm-plus", "15px"],
  ["text-title", "32px"],
  ["text-composer", "16px"],
] as const;

const fontSizesFor = (candidate: string) => {
  const sizes: string[] = [];
  parse(css).walkRules((rule) => {
    if (rule.selector !== `.${candidate}`) return;
    rule.walkDecls("font-size", (decl) => {
      sizes.push(decl.value);
    });
  });
  return sizes;
};

beforeAll(async () => {
  const compiler = await compile(
    await readFile(resolve("src/tailwind.css"), "utf8"),
    { base: resolve("src"), onDependency: () => {} },
  );
  css = compiler.build([
    "text-base",
    "text-canvas-base",
    "bg-canvas-base",
    ...fixedFontSizes.map(([candidate]) => candidate),
  ]);
});

describe("Canvas text-base theme contract", () => {
  it.each(fixedFontSizes)("keeps %s fixed at %s", (candidate, size) => {
    expect(fontSizesFor(candidate)).toEqual([size]);
  });

  it("keeps default text-base root-relative alongside fixed font sizes", () => {
    expect(fontSizesFor("text-base")).toEqual(["var(--text-base)"]);
    const defaults: string[] = [];
    parse(css).walkRules((rule) => {
      if (rule.selector !== ":root, :host") return;
      rule.walkDecls("--text-base", (decl) => {
        defaults.push(decl.value);
      });
    });
    expect(defaults).toEqual(["1rem"]);
  });

  it("generates a font size independently of the base surface color", () => {
    const rule = css.match(/\.text-base \{([^}]+)\}/)?.[1];
    expect(rule).toContain("font-size:");
    expect(rule).not.toMatch(/(?:^|\s)color:/);
    expect(css).toMatch(
      /\.text-canvas-base \{\s*color: var\(--oh-color-base\)/,
    );
    expect(css).toMatch(
      /\.bg-canvas-base \{\s*background-color: var\(--oh-color-base\)/,
    );
  });

  it("merges font sizes and Canvas text colors independently in either order", () => {
    expect(cn("text-sm text-canvas-base", "text-base text-contrast")).toBe(
      "text-base text-contrast",
    );
    expect(cn("text-contrast text-base", "text-canvas-base text-sm")).toBe(
      "text-canvas-base text-sm",
    );
  });
});

describe("Composer font role composition", () => {
  it("lets text-base and composer override each other independently of colors", () => {
    expect(
      cn("text-composer text-contrast", "text-base text-text-tertiary"),
    ).toBe("text-base text-text-tertiary");
    expect(
      cn("text-base text-text-tertiary", "text-composer text-contrast"),
    ).toBe("text-composer text-contrast");
  });

  it("merges font sizes independently of colors and keeps explicit leading", () => {
    expect(
      cn("text-composer text-contrast leading-5", "text-sm text-muted"),
    ).toBe("text-sm text-muted");
    expect(
      cn("text-sm text-muted leading-5", "text-composer text-contrast"),
    ).toBe("text-composer text-contrast");
    expect(cn("text-composer leading-5", "text-sm/6")).toBe("text-sm/6");
    expect(cn("text-sm/6", "text-composer leading-5")).toBe(
      "text-composer leading-5",
    );
  });
});
