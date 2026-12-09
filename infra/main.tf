# Serving layer: S3 (index) -> Lambda (pipeline) <- API Gateway HTTP API.

terraform {
  required_providers {
    aws     = { source = "hashicorp/aws", version = ">= 5.0" }
    archive = { source = "hashicorp/archive", version = ">= 2.4" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = "aws-rag", managed-by = "terraform" }
  }
}

locals {
  name        = "aws-rag"
  index_files = ["vectors.npy", "index.json"] # rag.index.INDEX_FILES
}

data "aws_caller_identity" "current" {}

# The index from `rag ingest`, versioned so a bad ingest can be rolled back.
resource "aws_s3_bucket" "index" {
  bucket        = "${local.name}-index-${data.aws_caller_identity.current.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_versioning" "index" {
  bucket = aws_s3_bucket.index.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "index" {
  bucket                  = aws_s3_bucket.index.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_object" "index" {
  for_each    = toset(local.index_files)
  bucket      = aws_s3_bucket.index.id
  key         = each.key
  source      = "${var.index_dir}/${each.key}"
  source_hash = filemd5("${var.index_dir}/${each.key}")
}

# Least privilege: write logs, read the index, invoke Bedrock models.
resource "aws_iam_role" "lambda" {
  name = local.name
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy_attachment" "logs" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role_policy" "lambda" {
  role = aws_iam_role.lambda.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "s3:GetObject", Resource = "${aws_s3_bucket.index.arn}/*" },
      { Effect = "Allow", Action = "bedrock:InvokeModel", Resource = "*" },
    ]
  })
}

# Built by infra/build.sh.
data "archive_file" "lambda" {
  type        = "zip"
  source_dir  = "${path.module}/build/lambda"
  output_path = "${path.module}/build/lambda.zip"
}

resource "aws_lambda_function" "rag" {
  function_name    = local.name
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.13"
  handler          = "rag.aws_lambda.handler"
  architectures    = ["arm64"]
  filename         = data.archive_file.lambda.output_path
  source_code_hash = data.archive_file.lambda.output_base64sha256
  timeout          = 120
  memory_size      = 512

  environment {
    variables = merge(var.lambda_env, {
      RAG_INDEX_BUCKET = aws_s3_bucket.index.id
      RAG_INDEX_DIR    = "/tmp/index"
    })
  }

  depends_on = [aws_cloudwatch_log_group.lambda]
}

# Quick create: every route and method invokes the function.
resource "aws_apigatewayv2_api" "http" {
  name          = local.name
  protocol_type = "HTTP"
  target        = aws_lambda_function.rag.arn
}

resource "aws_lambda_permission" "api" {
  statement_id  = "api-gateway"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.rag.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.http.execution_arn}/*"
}
