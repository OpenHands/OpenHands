// @vitest-environment node
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import { beforeAll, describe, expect, it } from "vitest";
import { extensionModuleCardPillClassName } from "#/utils/extension-module-card-classes";
import {
  asideFreeMainScrollClassName,
  settingsLayoutMainScrollClassName,
  settingsLikeMainScrollClassName,
} from "#/utils/settings-like-page-layout-classes";
import { cn } from "#/utils/utils";

let css: string;
const scrollRecipes = [
  settingsLikeMainScrollClassName,
  settingsLayoutMainScrollClassName,
  asideFreeMainScrollClassName,
];
beforeAll(async () => {
  const compiler = await compile(
    await readFile(resolve("src/tailwind.css"), "utf8"),
    { base: resolve("src"), onDependency: () => {} },
  );
  css = compiler.build([
    ...scrollRecipes.flatMap((recipe) => recipe.split(/\s+/)),
    ...extensionModuleCardPillClassName.split(/\s+/),
  ]);
});

const declarations = (candidate: string) => {
  const selector = `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}${candidate.startsWith("dark:") ? ":is(.dark *)" : ""}`;
  const result: Record<string, string> = {};
  parse(css).walkRules((rule) => {
    if (rule.selector !== selector) return;
    rule.walkDecls((decl) => {
      result[decl.prop] = decl.value;
    });
  });
  return result;
};

describe("Shared recipe CSS contracts", () => {
  it("reserves the same stable gutter in settings and aside-free shells", () => {
    const gutter = scrollRecipes.map((recipe) =>
      recipe
        .split(/\s+/)
        .find(
          (candidate) =>
            declarations(candidate)["scrollbar-gutter"] === "stable",
        ),
    );
    expect(gutter).toEqual([
      expect.any(String),
      expect.any(String),
      expect.any(String),
    ]);
  });

  it("keeps the dark-only four-percent white pill overlay and caller color precedence", () => {
    const overlay = extensionModuleCardPillClassName
      .split(/\s+/)
      .find((candidate) => candidate.startsWith("dark:bg-"));
    expect(overlay).toBeDefined();
    expect(declarations(overlay!)["background-color"]?.replace(/\s/g, "")).toBe(
      "rgba(255,255,255,0.04)",
    );
    expect(
      cn(extensionModuleCardPillClassName, "dark:bg-danger"),
    ).not.toContain(overlay);
    expect(cn("dark:bg-danger", extensionModuleCardPillClassName)).toContain(
      overlay,
    );
    expect(cn(extensionModuleCardPillClassName, "bg-danger")).toContain(
      overlay,
    );
  });
});
