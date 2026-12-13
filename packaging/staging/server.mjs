import { stageDependencies } from "./dependencies.mts";
import { spawnSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
} from "node:fs";
import { basename, dirname, join, resolve } from "node:path";

const packaging = dirname(import.meta.dirname);
const app = resolve(packaging, "../app");
const destination = resolve(
  process.argv[2] ?? join(packaging, "build/shared/Resources/tyloinfer-server"),
);
if (basename(destination) !== "tyloinfer-server")
  throw new Error("The staging directory must be named tyloinfer-server.");
const windows = process.platform === "win32";
const [major, minor, patch] = process.versions.node.split(".").map(Number);
if (major !== 24 || minor < 22 || (minor === 22 && patch < 3))
  throw new Error(
    "Stage with the official Node.js 24.22.3 or newer Node 24 distribution.",
  );
if (!["darwin", "win32", "linux"].includes(process.platform))
  throw new Error("Unsupported Server platform.");
const license = [
  join(dirname(process.execPath), "LICENSE"),
  join(dirname(process.execPath), "..", "LICENSE"),
].find(existsSync);
if (!license)
  throw new Error("Use the official Node archive, including its LICENSE.");

function run(command, args, cwd = app) {
  const cmd = windows && command === "pnpm";
  const result = spawnSync(
    cmd ? "cmd.exe" : command,
    cmd ? ["/d", "/c", command, ...args] : args,
    { cwd, stdio: "inherit" },
  );
  if (result.error) throw result.error;
  if (result.status !== 0)
    throw new Error(`${command} failed (${result.status ?? result.signal}).`);
}

run("pnpm", ["build:server"]);
mkdirSync(dirname(destination), { recursive: true });
rmSync(destination, { recursive: true, force: true });
mkdirSync(destination, { recursive: true });
stageDependencies(destination, ["onnxruntime-node", "fflate", "pdfjs-dist", "saxes", "ws"], run);
cpSync(join(app, "dist/server"), join(destination, "dist"), { recursive: true });
cpSync(join(app, "dist/shared/inference"), join(destination, "shared/inference"), { recursive: true });
const node = join(destination, windows ? "node.exe" : "node");
copyFileSync(process.execPath, node);
if (!windows) chmodSync(node, 0o755);
copyFileSync(license, join(destination, "LICENSE.node"));
for (const name of ["LICENSE", "NOTICE"])
  copyFileSync(join(app, "..", name), join(destination, name));
const identity = process.env.APPLE_SIGNING_IDENTITY;
if (process.platform === "darwin" && identity && identity !== "-") {
  const magic = new Set([
    0xfeedface, 0xfeedfacf, 0xcefaedfe, 0xcffaedfe, 0xcafebabe, 0xcafebabf,
    0xbebafeca, 0xbfbafeca,
  ]);
  const sign = (file, args = []) =>
    run("codesign", [
      "--force",
      "--sign",
      identity,
      "--options",
      "runtime",
      "--timestamp",
      ...args,
      file,
    ]);
  const visit = (directory) => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const file = join(directory, entry.name);
      if (entry.isDirectory()) visit(file);
      else if (
        entry.isFile() &&
        (/\.(node|dylib|so)$/.test(entry.name) || statSync(file).mode & 0o111)
      ) {
        const bytes = readFileSync(file);
        if (bytes.length >= 4 && magic.has(bytes.readUInt32BE(0))) sign(file);
      }
    }
  };
  visit(join(destination, "node_modules"));
  if (process.env.TYLOINFER_MEDIA_BIN) {
    for (const tool of ["ffmpeg", "ffprobe"]) sign(join(destination, tool));
  }
  sign(node, [
    "--entitlements",
    join(packaging, "macos/node-entitlements.plist"),
  ]);
}
run(node, [join(destination, "dist/main.js"), "--help"], destination);
console.log(`Staged ${basename(destination)} at ${destination}`);
