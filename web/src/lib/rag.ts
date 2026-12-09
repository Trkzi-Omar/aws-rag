// Contract of the Lambda behind API Gateway (src/rag/aws_lambda.py).

export type RagSource = { title: string; score: number }

export type RagAnswer = {
  answer: string
  // false: no chunk passed RAG_MIN_SCORE, so the model was never called.
  grounded: boolean
  sources: RagSource[]
}

export const MAX_QUESTION_LENGTH = 1000
