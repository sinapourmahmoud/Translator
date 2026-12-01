const BACKEND_URL = process.env.TRANSLATOR_API_URL ?? "http://127.0.0.1:8000";

export async function POST(request: Request) {
  let text: unknown;
  try {
    ({ text } = await request.json());
  } catch {
    return Response.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  if (typeof text !== "string" || text.trim() === "") {
    return Response.json({ error: "Text is required" }, { status: 400 });
  }

  try {
    const res = await fetch(`${BACKEND_URL}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      cache: "no-store",
    });

    const data = await res.json();
    if (!res.ok) {
      const detail = typeof data?.detail === "string" ? data.detail : "Translation failed";
      return Response.json({ error: detail }, { status: res.status });
    }
    return Response.json(data);
  } catch {
    return Response.json(
      { error: `Translator server is not reachable at ${BACKEND_URL}. Is server.py (or the api container) running?` },
      { status: 503 },
    );
  }
}
