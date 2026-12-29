import type { Plugin } from "unified";
import type { Element, Nodes, Root } from "hast";
import { visit } from "unist-util-visit";

/** The prefix `rehype-sanitize` puts on every id an author writes. */
export const AUTHORED_ID_PREFIX = "user-content-";

const HEADING = /^h[1-6]$/;

function textOf(node: Nodes): string {
  if (node.type === "text") return node.value;
  return "children" in node ? node.children.map(textOf).join("") : "";
}

/** GitHub's heading slug: lower case, punctuation dropped, spaces to hyphens. */
export function slugify(text: string) {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, "")
    .replace(/ /g, "-");
}

/**
 * Gives each heading without an id the id GitHub would give it, so a table of
 * contents written as `[Setup](#setup)` has somewhere to point. A repeated
 * heading gets `-1`, `-2`, and so on. Run it after `rehype-sanitize`, which
 * would prefix these ids a second time.
 */
export const rehypeHeadingIds: Plugin<[], Root> = () => (tree) => {
  const taken = new Set<string>();
  visit(tree, "element", (node: Element) => {
    if (!HEADING.test(node.tagName) || node.properties.id) return;
    const slug = slugify(textOf(node));
    if (!slug) return;
    let id = slug;
    for (let n = 1; taken.has(id); n += 1) id = `${slug}-${n}`;
    taken.add(id);
    const { properties } = node;
    properties.id = `${AUTHORED_ID_PREFIX}${id}`;
  });
};
