"""Deploy the assistant as S3 + Lambda + API Gateway, then print the URL to call.

The same script targets LocalStack or a real AWS account: boto3 reads AWS_ENDPOINT_URL
(see the README). Run `rag ingest` first; the index is uploaded to S3 as it is.
Environment variables named RAG_*, OLLAMA_* and BEDROCK_* are passed on to the Lambda.

    uv run --extra bedrock python deploy/deploy.py
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import boto3

from rag.config import Settings
from rag.index import INDEX_FILES

NAME = "aws-rag"
ROOT = Path(__file__).resolve().parent.parent
TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }
    ],
}


def main() -> None:
    lam = boto3.client("lambda")
    bucket = upload_index(Settings.from_env())
    function_arn = deploy_function(lam, bucket)
    url = deploy_api(lam, function_arn)
    print(f"\nDeployed. Try:\n  curl -s {url} -d '{{\"question\": \"J'\\''ai perdu ma carte\"}}'")


def upload_index(settings: Settings) -> str:
    s3 = boto3.client("s3")
    bucket = f"{NAME}-index-{boto3.client('sts').get_caller_identity()['Account']}"
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        region = s3.meta.region_name
        config = {} if region == "us-east-1" else {"LocationConstraint": region}
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration=config)
    for name in INDEX_FILES:
        s3.upload_file(str(settings.index_dir / name), bucket, name)
    print(f"index      s3://{bucket}")
    return bucket


def deploy_function(lam, bucket: str) -> str:
    code = build_package()
    env = {k: v for k, v in os.environ.items() if k.startswith(("RAG_", "OLLAMA_", "BEDROCK_"))}
    env |= {"RAG_INDEX_BUCKET": bucket, "RAG_INDEX_DIR": "/tmp/index"}
    config = {
        "Runtime": "python3.13",
        "Handler": "rag.aws_lambda.handler",
        "Timeout": 120,
        "MemorySize": 512,
        "Environment": {"Variables": env},
    }
    try:
        lam.update_function_code(FunctionName=NAME, ZipFile=code)
        lam.get_waiter("function_updated_v2").wait(FunctionName=NAME)
        arn = lam.update_function_configuration(FunctionName=NAME, **config)["FunctionArn"]
    except lam.exceptions.ResourceNotFoundException:
        role = lambda_role(bucket)
        arn = lam.create_function(
            FunctionName=NAME, Role=role, Code={"ZipFile": code}, Architectures=["arm64"], **config
        )["FunctionArn"]
    lam.get_waiter("function_updated_v2").wait(FunctionName=NAME)
    print(f"function   {arn}")
    return arn


def build_package() -> bytes:
    """The project and its dependencies, built for Lambda's Linux arm64 runtime."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "package"
        subprocess.run(
            ["uv", "pip", "install", "--quiet", "--target", str(target),
             "--python-platform", "aarch64-manylinux2014", "--python-version", "3.13",
             "--only-binary", ":all:", "--no-binary", "aws-rag", str(ROOT)],
            check=True,
        )  # fmt: skip
        return Path(shutil.make_archive(str(Path(tmp) / NAME), "zip", target)).read_bytes()


def lambda_role(bucket: str) -> str:
    """Least privilege: logs, read the index bucket, invoke Bedrock models."""
    iam = boto3.client("iam")
    try:
        return iam.get_role(RoleName=NAME)["Role"]["Arn"]
    except iam.exceptions.NoSuchEntityException:
        role = iam.create_role(RoleName=NAME, AssumeRolePolicyDocument=json.dumps(TRUST_POLICY))
    iam.attach_role_policy(
        RoleName=NAME,
        PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
    )
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{bucket}/*"},
            {"Effect": "Allow", "Action": "bedrock:InvokeModel", "Resource": "*"},
        ],
    }
    iam.put_role_policy(RoleName=NAME, PolicyName=NAME, PolicyDocument=json.dumps(policy))
    return role["Role"]["Arn"]


def deploy_api(lam, function_arn: str) -> str:
    """An HTTP API whose every route invokes the function (API Gateway quick create)."""
    api = boto3.client("apigatewayv2")
    existing = next((a for a in api.get_apis()["Items"] if a["Name"] == NAME), None)
    if existing is None:
        existing = api.create_api(Name=NAME, ProtocolType="HTTP", Target=function_arn)
        lam.add_permission(
            FunctionName=NAME,
            StatementId="api-gateway",
            Action="lambda:InvokeFunction",
            Principal="apigateway.amazonaws.com",
        )
    print(f"api        {existing['ApiEndpoint']}")
    return existing["ApiEndpoint"]


if __name__ == "__main__":
    main()
