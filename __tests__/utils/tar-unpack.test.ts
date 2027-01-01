import { describe, expect, it } from "vitest";
import { packTar, packTarGzip } from "#/utils/tar-gzip";
import {
  TarFormatError,
  TarTooLargeError,
  unpackTarGzip,
} from "#/utils/tar-unpack";

const files = [
  { name: "main.py", content: "print('hi')\n" },
  { name: "lib/util.py", content: "x = 1\n" },
  { name: "setup.sh", content: "#!/bin/sh\n", mode: 0o755 },
];
const budget = { maxTotalBytes: 1024 * 1024 };

/** ustar header field offsets, as `packTar` writes them. */
const TYPEFLAG_OFFSET = 156;
const PREFIX_OFFSET = 345;

describe("unpackTarGzip", () => {
  it("reads the files back out of a gzipped bundle", async () => {
    // Arrange
    const archive = new Uint8Array(await packTarGzip(files));

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries).toEqual([
      { path: "main.py", size: 12, text: "print('hi')\n" },
      { path: "lib/util.py", size: 6, text: "x = 1\n" },
      { path: "setup.sh", size: 10, text: "#!/bin/sh\n" },
    ]);
  });

  it("reads an uncompressed tar as well", async () => {
    // Act
    const entries = await unpackTarGzip(packTar(files), budget);

    // Assert
    expect(entries.map((entry) => entry.path)).toEqual([
      "main.py",
      "lib/util.py",
      "setup.sh",
    ]);
  });

  it("strips a leading ./ from member names", async () => {
    // Act
    const entries = await unpackTarGzip(
      packTar([{ name: "./main.py", content: "1" }]),
      budget,
    );

    // Assert
    expect(entries[0].path).toBe("main.py");
  });

  it("joins the ustar prefix field onto the name", async () => {
    // Arrange: a header whose directory part lives in the prefix field.
    const archive = packTar([{ name: "util.py", content: "1" }]);
    archive.set(new TextEncoder().encode("lib"), PREFIX_OFFSET);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries[0].path).toBe("lib/util.py");
  });

  it("reads a non-ASCII prefix as UTF-8, not windows-1252", async () => {
    // Arrange: the prefix field is decoded by the same helper as the name.
    const archive = packTar([{ name: "main.py", content: "1" }]);
    archive.set(new TextEncoder().encode("données"), PREFIX_OFFSET);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries[0].path).toBe("données/main.py");
  });

  it("skips members that are not regular files", async () => {
    // Arrange: mark the first member as a directory.
    const archive = packTar([
      { name: "lib", content: "" },
      { name: "main.py", content: "1" },
    ]);
    archive[TYPEFLAG_OFFSET] = "5".charCodeAt(0);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries.map((entry) => entry.path)).toEqual(["main.py"]);
  });

  it("names a member after the pax path record before it", async () => {
    // Arrange
    const longPath = `app/user/${"x".repeat(120)}.json`;
    const record = `path=${longPath}\n`;
    // A record's length counts its own three digits and the space.
    const paxContent = `${record.length + 4} ${record}`;
    const archive = packTar([
      { name: "././@PaxHeader", content: paxContent },
      { name: "app/user/xxxx", content: "1" },
      { name: "next.json", content: "2" },
    ]);
    archive[TYPEFLAG_OFFSET] = "x".charCodeAt(0);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries.map((entry) => entry.path)).toEqual([longPath, "next.json"]);
  });

  it("rejects a malformed pax header", async () => {
    // Arrange
    const archive = packTar([
      { name: "././@PaxHeader", content: "0 path=a\n" },
      { name: "a", content: "1" },
    ]);
    archive[TYPEFLAG_OFFSET] = "x".charCodeAt(0);

    // Act + Assert
    await expect(unpackTarGzip(archive, budget)).rejects.toBeInstanceOf(
      TarFormatError,
    );
  });

  it("marks content that is not UTF-8 as binary", async () => {
    // Arrange: overwrite the member's bytes with an invalid sequence.
    const archive = packTar([{ name: "model.bin", content: "AAAA" }]);
    archive.fill(0xff, 512, 516);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries).toEqual([{ path: "model.bin", size: 4, text: null }]);
  });

  it("returns no entries for an empty archive", async () => {
    // Act
    const entries = await unpackTarGzip(packTar([]), budget);

    // Assert
    expect(entries).toEqual([]);
  });

  it("rejects bytes that are not an archive", async () => {
    // Arrange: an error page instead of a tarball.
    const html = new TextEncoder().encode("<html>".padEnd(1024, "x"));

    // Act + Assert
    await expect(
      unpackTarGzip(new Uint8Array(html), budget),
    ).rejects.toBeInstanceOf(TarFormatError);
  });

  it("reads a non-ASCII member name as written, not as windows-1252", async () => {
    // Arrange — the packer writes names as UTF-8, and a byte-wise "ascii"
    // decode (which the WHATWG standard maps to windows-1252) garbles them.
    const archive = packTar([{ name: "café.py", content: "1" }]);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries[0].path).toBe("café.py");
  });

  it("falls back to the legacy 8-bit decoding for a non-UTF-8 name", async () => {
    // Arrange: a tar written before UTF-8 names were standard, carrying
    // Latin-1 0xe9. The bytes are not valid UTF-8, so they must decode as
    // windows-1252 rather than becoming a replacement character.
    const archive = packTar([{ name: "main.py", content: "1" }]);
    const legacyName = new Uint8Array([
      0x63, 0x61, 0x66, 0xe9, 0x2e, 0x70, 0x79, 0x00,
    ]);
    archive.fill(0, 0, 100);
    archive.set(legacyName, 0);

    // Act
    const entries = await unpackTarGzip(archive, budget);

    // Assert
    expect(entries[0].path).toBe("café.py");
    expect(entries[0].path).not.toContain("\uFFFD");
  });

  it("rejects an archive that unpacks past the size budget", async () => {
    // Act + Assert
    await expect(
      unpackTarGzip(packTar(files), { maxTotalBytes: 20 }),
    ).rejects.toBeInstanceOf(TarTooLargeError);
  });
});
