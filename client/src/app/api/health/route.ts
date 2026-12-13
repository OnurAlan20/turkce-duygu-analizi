const API = process.env.API_URL ?? "http://127.0.0.1:8000";

export async function GET() {
  try {
    const r = await fetch(`${API}/health`, { cache: "no-store" });
    return Response.json(await r.json());
  } catch {
    return Response.json({ models: null }, { status: 503 });
  }
}
