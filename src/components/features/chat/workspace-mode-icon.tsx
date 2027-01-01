import { Container, GitBranch, Laptop } from "lucide-react";
import type { WorkspaceMode } from "#/api/conversation-metadata-store";

export function WorkspaceModeIcon({ mode }: { mode: WorkspaceMode }) {
  if (mode === "new_worktree") {
    return (
      <GitBranch className="size-3.5 shrink-0" strokeWidth={1.85} aria-hidden />
    );
  }
  if (mode === "docker_container") {
    return (
      <Container className="size-3.5 shrink-0" strokeWidth={1.85} aria-hidden />
    );
  }

  return (
    <Laptop className="size-3.5 shrink-0" strokeWidth={1.85} aria-hidden />
  );
}
