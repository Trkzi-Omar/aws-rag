"use client"

import { ArrowUp, FileText, ShieldOff } from "lucide-react"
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
  "J'ai perdu ma carte, que dois-je faire ?",
  "Quel est le plafond de retrait de la carte Gold ?",
  "Combien coûte un virement international ?",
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
      <header className="bg-card/80 border-b backdrop-blur-sm">
        <div className="mx-auto flex h-14 w-full max-w-5xl items-center justify-between px-4">
          <h1 className="flex items-center gap-2.5 text-[17px] font-light tracking-tight">
            <span aria-hidden className="bg-signal size-2.5 rotate-45 rounded-[2px]" />
            <span>
              Assistant <span className="font-semibold">service</span>{" "}
              <span className="text-muted-foreground">client</span>
            </span>
          </h1>
          <p className="text-muted-foreground hidden font-mono text-[11px] tracking-[0.18em] uppercase sm:block">
            Documentation · sources citées
          </p>
        </div>
      </header>

      <div className="mx-auto flex min-h-0 w-full max-w-3xl flex-1 flex-col px-4">
      <ChatContainerRoot className="relative flex-1">
        <ChatContainerContent className="gap-6 py-6">
          {turns.length === 0 && <EmptyState onPick={ask} />}
          {turns.map((turn, i) => (
            <TurnView key={i} turn={turn} />
          ))}
          {loading && (
            <Loader variant="text-shimmer" text="Recherche dans la documentation…" className="font-mono text-xs" />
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
    <div className="pb-4">
      <PromptInput
        value={input}
        onValueChange={setInput}
        isLoading={busy}
        onSubmit={send}
        className="bg-card focus-within:border-signal/60 rounded-xl shadow-[0_1px_2px_rgb(0_0_0/0.04),0_12px_32px_-12px_rgb(0_0_0/0.12)] transition-colors"
      >
        <PromptInputTextarea
          placeholder="Posez votre question…"
          maxLength={MAX_QUESTION_LENGTH}
          aria-label="Votre question"
        />
        <PromptInputActions className="justify-between px-2 pt-1">
          <span className="text-muted-foreground text-xs">
            Chaque question est traitée seule. Ne saisissez jamais vos codes ou numéros de carte.
          </span>
          <PromptInputAction tooltip="Envoyer">
            <Button
              size="icon"
              className="rounded-md transition-transform active:scale-95"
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
    <div className="flex flex-col items-center gap-10 pt-14 text-center sm:pt-20">
      <div className="flex flex-col items-center gap-4">
        <span className="bg-card text-muted-foreground inline-flex items-center gap-2 rounded-full border px-3 py-1 font-mono text-[11px] tracking-[0.16em] uppercase shadow-xs">
          <span aria-hidden className="bg-signal size-1.5 rounded-full" />
          Réponses sourcées
        </span>
        <h2 className="text-4xl font-normal tracking-tight text-balance sm:text-5xl">
          Comment pouvons&#8209;nous vous aider&nbsp;?
        </h2>
        <p className="text-muted-foreground max-w-md text-base text-pretty">
          Cartes, virements, opposition, frais : posez votre question en français ou en anglais.
        </p>
      </div>
      <div className="grid w-full gap-2 sm:grid-cols-2">
        {SUGGESTIONS.map((s, i) => (
          <PromptSuggestion
            key={s}
            onClick={() => onPick(s)}
            className="bg-card hover:border-signal/50 hover:bg-card group h-auto justify-start gap-3 rounded-lg px-4 py-3 text-left text-sm font-normal whitespace-normal shadow-xs transition-colors"
          >
            <span className="text-muted-foreground group-hover:text-signal font-mono text-[11px] tabular-nums transition-colors">
              {String(i + 1).padStart(2, "0")}
            </span>
            <span>{s}</span>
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
        <MessageContent className="bg-primary text-primary-foreground max-w-[80%] rounded-lg rounded-br-sm px-4 py-2.5">
          {turn.text}
        </MessageContent>
      </Message>
    )
  }

  const { answer } = turn
  return (
    <Message className="bg-card flex-col items-start gap-3 rounded-xl border p-5 shadow-[0_1px_2px_rgb(0_0_0/0.03)]">
      <Markdown className="prose prose-sm dark:prose-invert prose-a:text-signal max-w-none">
        {answer.answer}
      </Markdown>
      {answer.grounded ? (
        <SourceList sources={answer.sources} />
      ) : (
        <p className="text-muted-foreground flex items-center gap-2 border-t pt-3 text-xs">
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
    <div className="flex w-full flex-wrap items-center gap-1.5 border-t pt-3">
      <span className="text-muted-foreground mr-1 inline-flex items-center gap-1.5 font-mono text-[11px] tracking-[0.14em] uppercase">
        <FileText className="text-signal size-3.5" />
        Sources
      </span>
      {sources.map((source, i) => (
        <HoverCard key={source.title}>
          <HoverCardTrigger
            render={<span />}
            className="bg-background text-muted-foreground hover:border-signal/50 hover:text-foreground inline-flex h-7 max-w-64 cursor-default items-center gap-1.5 rounded-full border px-2.5 text-xs transition-colors"
          >
            <span className="text-signal font-mono font-medium tabular-nums">{i + 1}</span>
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
