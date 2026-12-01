/**
 * Who sent the user message right below it. A message bubble keeps its
 * distance from the message before it with a top margin; the label takes that
 * margin over and sits just above the bubble, on the bubble's side.
 */
export function AllHandsAuthor({ author }: { author: string }) {
  return (
    <div
      data-testid="all-hands-author"
      className="-mb-5 mt-6 w-fit self-end px-1 text-xs text-muted"
    >
      {author}
    </div>
  );
}
