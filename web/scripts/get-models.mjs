// Fetch the models the site needs from this repository's release, unless web/export/export.py already made them here.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const RELEASE = "https://github.com/mayank-pillai-99/manga-sfx-reader/releases/download/models-v1";
const files = JSON.parse(readFileSync("scripts/models.json", "utf8"));

mkdirSync("public/models", { recursive: true });
await Promise.all(Object.entries(files).map(async ([name, sha256]) => {
  const path = `public/models/${name}`;
  if (existsSync(path)) return;
  const reply = await fetch(`${RELEASE}/${name}`);
  if (!reply.ok) throw new Error(`${name}: ${reply.status}`);
  const data = Buffer.from(await reply.arrayBuffer());
  if (createHash("sha256").update(data).digest("hex") !== sha256) throw new Error(`${name} is not the expected file`);
  writeFileSync(path, data);
  console.log(name, `${Math.round(data.length / 1e6)} MB`);
}));
