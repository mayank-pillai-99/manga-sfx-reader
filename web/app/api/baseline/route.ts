// Pass a page to baseline/serve.py on this machine. The authors' models cannot run in the browser: see README.md.
const SERVER = "http://127.0.0.1:8765";
const LIMIT = 30_000_000;

export async function POST(request: Request) {
  const image = await request.arrayBuffer();
  if (!image.byteLength || image.byteLength > LIMIT) return Response.json({ error: "Send one image, up to 30 MB." }, { status: 413 });
  try {
    const reply = await fetch(SERVER, { method: "POST", body: image });
    return Response.json(await reply.json(), { status: reply.status });
  } catch {
    return Response.json({ error: "The baseline server is not running. Start it with: python baseline/serve.py" }, { status: 503 });
  }
}
