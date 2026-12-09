# The handler logs one JSON line per answer; these filters turn it into metrics.

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 30
}

resource "aws_cloudwatch_log_metric_filter" "questions" {
  name           = "questions"
  log_group_name = aws_cloudwatch_log_group.lambda.name
  pattern        = "{ $.event = \"answer\" }"
  metric_transformation {
    name      = "Questions"
    namespace = local.name
    value     = "1"
  }
}

resource "aws_cloudwatch_log_metric_filter" "refusals" {
  name           = "refusals"
  log_group_name = aws_cloudwatch_log_group.lambda.name
  pattern        = "{ $.event = \"answer\" && $.refused = 1 }"
  metric_transformation {
    name      = "Refusals"
    namespace = local.name
    value     = "1"
  }
}

resource "aws_sns_topic" "alerts" {
  name = "${local.name}-alerts"
}

# A refusal spike means documents are missing or min_score drifted after a re-ingest.
# Below 10 questions in 15 minutes the rate is noise: one refusal would read as 100 %.
resource "aws_cloudwatch_metric_alarm" "refusal_rate" {
  alarm_name          = "${local.name}-refusal-rate"
  comparison_operator = "GreaterThanThreshold"
  threshold           = var.max_refusal_rate
  evaluation_periods  = 1
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]

  metric_query {
    id          = "rate"
    expression  = "IF(questions >= 10, FILL(refusals, 0) / questions, 0)"
    label       = "Refusal rate"
    return_data = true
  }

  metric_query {
    id = "questions"
    metric {
      namespace   = local.name
      metric_name = "Questions"
      period      = 900
      stat        = "Sum"
    }
  }

  metric_query {
    id = "refusals"
    metric {
      namespace   = local.name
      metric_name = "Refusals"
      period      = 900
      stat        = "Sum"
    }
  }
}
