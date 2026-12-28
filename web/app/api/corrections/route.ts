// Corrections are added to data/corrections.jsonl, one JSON object per line. The file is not in git.
import { appendFile, mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { type Correction, isCorrection } from "../../lib/corrections";

const FILE = path.join(process.cwd(), "..", "data", "corrections.jsonl");

export async function GET() {
  const text = await readFile(FILE, "utf8").catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return "";
    throw error;
  });
  return Response.json(text.split("\n").filter(Boolean).map((line) => JSON.parse(line) as Correction));
}

export async function POST(request: Request) {
  // Only this app may write: another site's page cannot send JSON here without the browser asking first.
  if (!request.headers.get("content-type")?.startsWith("application/json")) return Response.json({ error: "Send JSON." }, { status: 415 });
  const entry: unknown = await request.json().catch(() => null);
  if (!isCorrection(entry)) return Response.json({ error: "That is not a correction." }, { status: 400 });
  await mkdir(path.dirname(FILE), { recursive: true });
  await appendFile(FILE, JSON.stringify(entry) + "\n");
  return Response.json({ saved: true });
}
