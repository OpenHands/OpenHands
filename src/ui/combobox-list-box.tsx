import { ListBox } from "@heroui/react";
import React, { useContext } from "react";
import { ComboBoxStateContext } from "react-aria-components";

const collectionIds = new WeakMap<object, number>();
let nextCollectionId = 0;

function getCollectionId(collection: object | undefined) {
  if (!collection) return 0;
  let id = collectionIds.get(collection);
  if (id === undefined) {
    nextCollectionId += 1;
    id = nextCollectionId;
    collectionIds.set(collection, id);
  }
  return id;
}

/**
 * HeroUI `ListBox` for a ComboBox popover whose items are grouped in
 * `ListBox.Section`s.
 *
 * While the user types, react-stately filters a sectioned ComboBox by copying
 * each section into a plain object with a `childNodes` field. React's
 * development build diffs the previous and next props of every committed
 * render, so moving from the full list to a filtered one reads `childNodes`
 * on a real collection node. That getter throws, which leaves React unable to
 * commit and freezes the page. Remounting the list box whenever the displayed
 * collection changes gives React nothing to diff across that change.
 */
export function ComboBoxListBox(props: React.ComponentProps<typeof ListBox>) {
  const state = useContext(ComboBoxStateContext);
  return <ListBox key={getCollectionId(state?.collection)} {...props} />;
}
