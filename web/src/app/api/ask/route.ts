import { MAX_QUESTION_LENGTH } from "@/lib/rag"

// The browser talks to this route, never to API Gateway directly: the endpoint stays
// server-side and no CORS setup is needed on the API.
const TIMEOUT_MS = 150_000 // above the Lambda's 120 s timeout, to surface its own error

export async function POST(request: Request) {
  const apiUrl = process.env.RAG_API_URL
  if (!apiUrl) {
    return Response.json({ error: "RAG_API_URL is not set" }, { status: 500 })
  }

  const body = await request.json().catch(() => null)
  const question = typeof body?.question === "string" ? body.question.trim() : ""
  if (!question || question.length > MAX_QUESTION_LENGTH) {
    return Response.json(
      { error: `question must be 1 to ${MAX_QUESTION_LENGTH} characters` },
      { status: 400 }
    )
  }

  try {
    const upstream = await fetch(apiUrl, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
      // Stop waiting if the visitor leaves (an invocation already started still runs to the end).
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(TIMEOUT_MS)]),
    })
    const payload = await upstream.json()
    return Response.json(payload, { status: upstream.status })
  } catch (error) {
    console.error("RAG API call failed", error)
    return Response.json({ error: "the assistant is unreachable" }, { status: 502 })
  }
}
