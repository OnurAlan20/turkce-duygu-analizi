const API = process.env.API_URL ?? "http://127.0.0.1:8000";

export async function POST(request: Request) {
  const body = await request.json();
  try {
    const r = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    return Response.json(data, { status: r.status });
  } catch {
    return Response.json(
      { detail: "Tahmin sunucusuna ulaşılamadı. `uvicorn api.server:app --port 8000` çalışıyor mu?" },
      { status: 503 },
    );
  }
}
