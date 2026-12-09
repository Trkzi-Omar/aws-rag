"use client"

import { ArrowUp, ArrowUpRight, FileText, ShieldOff } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import {
  ChatContainerContent,
  ChatContainerRoot,
} from "@/components/ui/chat-container"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { Loader } from "@/components/ui/loader"
import { Markdown } from "@/components/ui/markdown"
import { Message, MessageContent } from "@/components/ui/message"
import {
  PromptInput,
  PromptInputAction,
  PromptInputActions,
  PromptInputTextarea,
} from "@/components/ui/prompt-input"
import { PromptSuggestion } from "@/components/ui/prompt-suggestion"
import { ScrollButton } from "@/components/ui/scroll-button"
import { MAX_QUESTION_LENGTH, type RagAnswer, type RagSource } from "@/lib/rag"

type Turn = { role: "user"; text: string } | { role: "assistant"; answer: RagAnswer }

type Failure = { text: string; question: string }

const SUGGESTIONS = [
  "J'ai perdu ma carte, que dois-je faire\u00a0?",
  "Quel est le plafond de retrait de la carte Gold\u00a0?",
  "Combien coûte un virement international\u00a0?",
  "How much is a cash withdrawal in the US?",
]

export function Chat() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [loading, setLoading] = useState(false)
  const [failure, setFailure] = useState<Failure | null>(null)

  async function fetchAnswer(question: string) {
    setLoading(true)
    setFailure(null)
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error ?? `HTTP ${res.status}`)
      setTurns((prev) => [...prev, { role: "assistant", answer: data }])
    } catch (error) {
      setFailure({ text: error instanceof Error ? error.message : String(error), question })
    } finally {
      setLoading(false)
    }
  }

  function ask(question: string) {
    question = question.trim()
    // A pending failure blocks new questions: the user retries it first.
    if (!question || loading || failure) return
    setTurns((prev) => [...prev, { role: "user", text: question }])
    fetchAnswer(question)
  }

  return (
    <div className="flex h-dvh w-full flex-col">
      {/* Type scale: 11 mono labels, 13 meta, 15 body, 34/44 display. Spacing: 4px steps. */}
      <header className="bg-card border-b">
        <div className="mx-auto flex h-14 w-full max-w-5xl items-center justify-between px-4 sm:px-6">
          <h1 className="flex items-center gap-2.5 text-[15px] font-semibold tracking-[-0.01em]">
            <span aria-hidden className="bg-signal size-2 rotate-45 rounded-[1px]" />
            Assistant service client
          </h1>
          <p className="text-muted-foreground hidden font-mono text-[11px] tracking-[0.12em] uppercase sm:block">
            Documentation · sources citées
          </p>
        </div>
      </header>

      <div className="mx-auto flex min-h-0 w-full max-w-3xl flex-1 flex-col px-4 sm:px-6">
      <ChatContainerRoot className="relative flex-1">
        <ChatContainerContent className="gap-8 py-8">
          {turns.length === 0 && <EmptyState onPick={ask} />}
          {turns.map((turn, i) => (
            <TurnView key={i} turn={turn} />
          ))}
          {loading && (
            <Loader variant="text-shimmer" text="Recherche dans la documentation…" className="text-[13px]" />
          )}
          {failure && (
            <div className="flex flex-col items-start gap-2">
              <p className="text-destructive text-sm">
                Le service n’a pas répondu ({failure.text}).
              </p>
              <Button variant="outline" size="sm" onClick={() => fetchAnswer(failure.question)}>
                Réessayer
              </Button>
            </div>
          )}
        </ChatContainerContent>
        <div className="absolute right-0 bottom-4">
          <ScrollButton />
        </div>
      </ChatContainerRoot>

      <Composer busy={loading || failure !== null} onSend={ask} />
      </div>
    </div>
  )
}

// Owns the draft, so typing re-renders only the input, not every past answer.
function Composer({ busy, onSend }: { busy: boolean; onSend: (q: string) => void }) {
  const [input, setInput] = useState("")
  const canSend = !busy && input.trim() !== ""

  function send() {
    if (!canSend) return
    onSend(input)
    setInput("")
  }

  return (
    <div className="pb-6">
      <PromptInput
        value={input}
        onValueChange={setInput}
        isLoading={busy}
        onSubmit={send}
        className="bg-card rounded-2xl border-transparent shadow-[0_1px_2px_rgb(28_25_23/0.06),0_8px_24px_-8px_rgb(28_25_23/0.14)] transition-shadow focus-within:shadow-[0_0_0_1px_var(--signal),0_8px_24px_-8px_rgb(28_25_23/0.14)]"
      >
        <PromptInputTextarea
          placeholder="Posez votre question…"
          maxLength={MAX_QUESTION_LENGTH}
          aria-label="Votre question"
        />
        <PromptInputActions className="justify-between px-2 pt-1">
          <span className="text-muted-foreground text-[12px]">
            Chaque question est traitée seule. Ne saisissez jamais vos codes ou numéros de carte.
          </span>
          <PromptInputAction tooltip="Envoyer">
            <Button
              size="icon"
              className="hover:bg-signal hover:text-primary rounded-lg transition-[background-color,color,transform] active:scale-95"
              disabled={!canSend}
              onClick={send}
              aria-label="Envoyer"
            >
              <ArrowUp />
            </Button>
          </PromptInputAction>
        </PromptInputActions>
      </PromptInput>
    </div>
  )
}

function EmptyState({ onPick }: { onPick: (q: string) => void }) {
  return (
    <div className="flex flex-col items-center gap-10 pt-16 text-center sm:pt-24">
      <div className="flex max-w-xl flex-col items-center gap-3">
        <h2 className="text-[34px] leading-[1.1] font-medium tracking-[-0.025em] text-balance sm:text-[44px]">
          Comment pouvons&#8209;nous vous aider&nbsp;?
        </h2>
        <p className="text-muted-foreground max-w-md text-[15px] leading-relaxed text-pretty">
          Cartes, virements, opposition, frais : posez votre question en français ou en anglais.
        </p>
      </div>
      <div className="grid w-full gap-2 sm:grid-cols-2">
        {SUGGESTIONS.map((s) => (
          <PromptSuggestion
            key={s}
            onClick={() => onPick(s)}
            className="bg-card hover:border-signal hover:bg-card group h-auto w-full justify-between gap-4 rounded-xl px-4 py-3.5 text-left text-[14px] font-normal whitespace-normal transition-colors"
          >
            <span>{s}</span>
            <ArrowUpRight className="text-muted-foreground group-hover:text-signal-ink size-4 shrink-0 transition-colors" />
          </PromptSuggestion>
        ))}
      </div>
    </div>
  )
}

function TurnView({ turn }: { turn: Turn }) {
  if (turn.role === "user") {
    return (
      <Message className="justify-end">
        <MessageContent className="bg-primary text-primary-foreground max-w-[80%] rounded-2xl rounded-br-md px-4 py-2.5 text-[15px]">
          {turn.text}
        </MessageContent>
      </Message>
    )
  }

  const { answer } = turn
  return (
    <Message className="bg-card flex-col items-start gap-4 rounded-2xl border p-6">
      <Markdown className="prose dark:prose-invert prose-a:text-signal-ink max-w-none text-[15px]/[1.65] [&>*:first-child]:mt-0 [&>*:last-child]:mb-0 [&_p]:my-3">
        {answer.answer}
      </Markdown>
      {answer.grounded ? (
        <SourceList sources={answer.sources} />
      ) : (
        <p className="text-muted-foreground flex w-full items-center gap-2 border-t pt-4 text-[13px]">
          <span className="bg-muted grid size-6 shrink-0 place-items-center rounded-md">
            <ShieldOff className="size-3.5" />
          </span>
          Aucun passage pertinent dans la documentation : le modèle n’a pas été appelé.
        </p>
      )}
    </Message>
  )
}

// Numbered like the prompt, so [1] in the answer is the first chip.
function SourceList({ sources }: { sources: RagSource[] }) {
  return (
    <div className="flex w-full flex-wrap items-center gap-2 border-t pt-4">
      <span className="text-muted-foreground mr-1 inline-flex items-center gap-1.5 font-mono text-[11px] tracking-[0.12em] uppercase">
        <FileText className="text-signal-ink size-3.5" />
        Sources
      </span>
      {sources.map((source, i) => (
        <HoverCard key={source.title}>
          <HoverCardTrigger
            render={<span />}
            className="bg-background text-muted-foreground hover:border-signal hover:text-foreground inline-flex h-7 max-w-64 cursor-default items-center gap-1.5 rounded-full border px-2.5 text-[12px] transition-colors"
          >
            <span className="text-signal-ink font-mono font-medium tabular-nums">{i + 1}</span>
            <span className="truncate">{source.title.split(" > ").at(-1)}</span>
          </HoverCardTrigger>
          <HoverCardContent>
            <p className="font-medium">{source.title}</p>
            <p className="text-muted-foreground mt-1 text-xs tabular-nums">
              Similarité {source.score.toFixed(2)}
            </p>
          </HoverCardContent>
        </HoverCard>
      ))}
    </div>
  )
}
