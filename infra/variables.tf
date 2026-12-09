variable "region" {
  type    = string
  default = "eu-west-1"
}

variable "index_dir" {
  description = "Directory written by `rag ingest`."
  type        = string
  default     = "../.index"
}

variable "lambda_env" {
  description = "RAG_*, OLLAMA_* and BEDROCK_* settings for the Lambda (see .env.example)."
  type        = map(string)
  default     = {}
}

variable "max_refusal_rate" {
  description = "Alarm when more than this share of questions is refused over 15 minutes."
  type        = number
  default     = 0.5
}

output "api_endpoint" {
  value = aws_apigatewayv2_api.http.api_endpoint
}

output "alerts_topic_arn" {
  description = "Subscribe an email or a pager to receive the refusal-rate alarm."
  value       = aws_sns_topic.alerts.arn
}
