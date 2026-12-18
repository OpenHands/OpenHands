// @vitest-environment node
import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { readMarketplaceFiles } from "../../scripts/marketplace-files";

it("limits preview bytes and excludes unlisted files and symlink escapes", () => {
  const root = mkdtempSync(join(tmpdir(), "app-previews-"));
  try {
    const dir = join(root, "apps/whiteboard");
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, ".env"), "private");
    writeFileSync(join(dir, "README.md"), Buffer.alloc(65537, 65));
    writeFileSync(join(dir, "LICENSE"), Buffer.from([0, 1]));
    writeFileSync(join(root, "board.jsx"), "outside");
    symlinkSync(root, join(dir, "src"), "junction");
    const automation = join(root, "automations/catalog/example");
    mkdirSync(automation, { recursive: true });
    writeFileSync(
      join(automation, "manifest.json"),
      JSON.stringify({
        setup: {
          bundle: {
            files: {
              "main.py": "../board.jsx",
              "hidden.py": "apps/whiteboard/.env",
            },
          },
        },
      }),
    );
    const template = readMarketplaceFiles(root).find(
      ({ key }) => key === "automation:example",
    );
    expect(template?.files.map((file) => file.path)).toEqual(["manifest.json"]);
    const app = readMarketplaceFiles(root).find(
      ({ key }) => key === "app:whiteboard",
    );
    expect(app?.files).toMatchObject([
      { path: "README.md", content: null, sizeBytes: 65537 },
      { path: "LICENSE", content: null },
    ]);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
