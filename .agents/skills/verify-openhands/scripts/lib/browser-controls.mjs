// Project roles and states from Playwright's snapshot. Snapshot text and
// children can contain field values and must never be copied into output.
const readOptions = { timeout: 2_000 };
const controlRoles = new Set(
  "button checkbox combobox link listbox menuitem menuitemcheckbox menuitemradio option radio scrollbar searchbox slider spinbutton switch tab textbox treeitem".split(
    " ",
  ),
);

function* descendants(nodes) {
  for (const node of nodes) {
    if (typeof node === "string" || node.ariaHidden) continue;
    yield node;
    yield* descendants(node.children ?? []);
  }
}

async function currentDialog(page, nodes, active) {
  const dialogs = nodes.filter(
    ({ role }) => role === "dialog" || role === "alertdialog",
  );
  if (dialogs.length < 2) return dialogs[0];

  // Focus can still belong to a drawer underneath the command menu. Hit-test
  // the visible part of each dialog without moving the mouse or scrolling.
  const exposed = await Promise.all(
    dialogs.map(
      (dialog) =>
        dialog.ref &&
        page.getByRef(dialog.ref).evaluate(
          (el) => {
            const r = el.getBoundingClientRect();
            const x = (Math.max(0, r.left) + Math.min(innerWidth, r.right)) / 2;
            const y =
              (Math.max(0, r.top) + Math.min(innerHeight, r.bottom)) / 2;
            const hit = document.elementFromPoint(x, y);
            return (
              hit?.closest('dialog,[role="dialog"],[role="alertdialog"]') === el
            );
          },
          undefined,
          readOptions,
        ),
    ),
  );
  const foreground = dialogs.filter((_, i) => exposed[i]);
  const candidates = foreground.length ? foreground : dialogs;
  return (
    candidates.findLast((node) => [...descendants([node])].includes(active)) ??
    candidates.at(-1)
  );
}

async function keyboardFocus(page) {
  // :focus reaches the inner control of an open shadow root. For embedded
  // pages, only the frame that owns the receiver reports its element.
  for (const frame of page.frames()) {
    const focused = frame.locator(":focus").last();
    const tag = await focused.evaluateAll(([el]) =>
      document.hasFocus() ? (el ?? document.activeElement)?.localName : null,
    );
    if (!tag || tag === "iframe" || tag === "frame") continue;
    if (tag === "body" || tag === "html") return { tag };
    const [node] = await focused.ariaSnapshotJSON({
      mode: "ai",
      depth: 1,
      ...readOptions,
    });
    // A snapshot can unwrap a generic element and start at its child.
    if (
      node?.ref &&
      (await page
        .getByRef(node.ref)
        .evaluate((el) => el.matches(":focus"), undefined, readOptions))
    ) {
      return { tag, node };
    }
    return { tag };
  }
  return null;
}

function readFalseStates(el) {
  const states = {};
  // Playwright omits false from the snapshot, both when a toggle is off
  // and when that state does not apply (e.g. an ordinary push button).
  for (const key of ["checked", "expanded", "pressed", "selected"]) {
    if (el.getAttribute(`aria-${key}`) === "false") states[key] = false;
  }
  if (el.matches('input[type="checkbox"],input[type="radio"]') && !el.checked)
    states.checked = false;
  if (el.matches("option") && !el.selected) states.selected = false;
  if (el.matches("summary") && !el.parentElement?.open) states.expanded = false;
  return states;
}

export async function discoverControls(page) {
  const receiver = await keyboardFocus(page);
  const tree = await page.ariaSnapshotJSON({ mode: "ai" });
  const nodes = [...descendants(tree)];
  // A focused node can be inside an aria-hidden background subtree. Keep its
  // identity even if the full snapshot supplies no usable ref for it.
  const active =
    receiver?.node &&
    (nodes.find((node) => node.ref === receiver.node.ref) ?? {
      ...receiver.node,
      ref: undefined,
    });
  const dialog = await currentDialog(page, nodes, active);
  const controls = (
    dialog ? [...descendants(dialog.children ?? [])] : nodes
  ).filter((node) => controlRoles.has(node.role) || node.cursor === "pointer");
  const targets = [...new Set([dialog, active, ...controls].filter(Boolean))];

  const secrets = (
    await Promise.all(
      page
        .frames()
        .map((frame) =>
          frame
            .locator('input[type="password"]')
            .evaluateAll((fields) =>
              fields.map((field) => field.value).filter(Boolean),
            ),
        ),
    )
  )
    .flat()
    .sort((a, b) => b.length - a.length);

  const descriptions = new Map(
    await Promise.all(
      targets.map(async (node) => {
        const row = {
          role: node.role,
          name: node.name ?? "",
          selector: node.ref ? `aria-ref=${node.ref}` : null,
        };
        if (node.ref)
          Object.assign(
            row,
            await page
              .getByRef(node.ref)
              .evaluate(readFalseStates, undefined, readOptions),
          );
        for (const key of [
          "checked",
          "disabled",
          "expanded",
          "pressed",
          "selected",
          "invalid",
        ]) {
          if (node[key] !== undefined) row[key] = node[key];
        }
        return [node, row];
      }),
    ),
  );

  // AI snapshots can elide accessible names already conveyed by child nodes.
  // Read the complete name via a normalized locator. Scoped snapshots replace
  // a frame's ref table, so resolve all locators first and restore the table.
  const unnamed = targets.filter(
    (n) => controlRoles.has(n.role) && n.ref && !n.name,
  );
  if (unnamed.length) {
    const stable = await Promise.all(
      unnamed.map((n) => page.getByRef(n.ref).normalize()),
    );
    const names = await Promise.all(
      stable.map((loc) => loc.ariaSnapshotJSON({ depth: 1, ...readOptions })),
    );
    unnamed.forEach((n, i) => {
      descriptions.get(n).name = names[i][0]?.name ?? "";
    });
    const refreshed = await page.ariaSnapshotJSON({ mode: "ai" });
    const liveRefs = new Set([...descendants(refreshed)].map((n) => n.ref));
    for (const [node, row] of descriptions) {
      if (!liveRefs.has(node.ref)) row.selector = null;
    }
  }

  for (const row of descriptions.values()) {
    for (const secret of secrets)
      row.name = row.name.replaceAll(secret, "********");
  }
  const rows = controls.map((n) => descriptions.get(n));
  const groups = Map.groupBy(rows, (row) =>
    JSON.stringify([row.role, row.name]),
  );
  for (const group of groups.values()) {
    if (group.length > 1)
      for (const row of group) row.sameRoleAndName = group.length;
  }
  return {
    dialog: descriptions.get(dialog) ?? null,
    focus: receiver ? { tag: receiver.tag, ...descriptions.get(active) } : null,
    controls: rows,
  };
}
