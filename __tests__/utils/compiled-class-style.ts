import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";

/** Compile the classes rendered by a real consumer, not a copied fixture recipe. */
export async function compiledClassStyle(className: string, variant = "") {
  const classes = className.split(/\s+/).filter(Boolean);
  const compiler = await compile(
    await readFile(resolve("src/tailwind.css"), "utf8"),
    {
      base: resolve("src"),
      onDependency: () => {},
    },
  );
  const selectors = new Set(
    classes
      .filter((candidate) =>
        variant
          ? candidate.startsWith(`${variant}:`)
          : !candidate.includes(":"),
      )
      .flatMap((candidate) => {
        const base = `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`;
        return [base, `${base}:is(.dark *)`];
      }),
  );
  const declarations: Record<string, string> = {};
  parse(compiler.build(classes)).walkRules((rule) => {
    if (!selectors.has(rule.selector)) return;
    rule.walkDecls((decl) => {
      declarations[decl.prop] = decl.value;
    });
  });
  return declarations;
}
