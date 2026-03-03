#!/usr/bin/env bash
# deploy_agentcore.sh — Deploy GPU Scheduler Agent to AgentCore Runtime
#
# Usage:
#   ./scripts/deploy_agentcore.sh <env> [--account <aws-account-id>] [--region <aws-region>]
#
# ENV: dev | staging | prod  (required)
#
# Prerequisites:
#   - AWS CLI configured with appropriate credentials
#   - AgentCore CLI installed (pip install bedrock-agentcore-starter-toolkit)
#   - Python 3.11+
#   - requirements.txt present at project root
#
# Deployment mode: direct_code_deploy (no Docker/CodeBuild required)
#
# Requirements: 8.3, 8.4

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VALID_ENVS=("dev" "staging" "prod")
ENV=""
AWS_ACCOUNT_OVERRIDE=""
AWS_REGION_OVERRIDE=""

# ── Argument parsing ────────────────────────────────────────────────────

usage() {
  echo "Usage: $0 <env> [--account <aws-account-id>] [--region <aws-region>]"
  echo "  env: dev | staging | prod"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --account)
      AWS_ACCOUNT_OVERRIDE="$2"; shift 2 ;;
    --region)
      AWS_REGION_OVERRIDE="$2"; shift 2 ;;
    --help|-h)
      usage ;;
    *)
      if [[ -z "$ENV" ]]; then
        ENV="$1"; shift
      else
        echo "ERROR: Unexpected argument '$1'"; usage
      fi ;;
  esac
done

[[ -z "$ENV" ]] && { echo "ERROR: Environment is required."; usage; }

# ── Helpers ──────────────────────────────────────────────────────────────

log()  { echo "[agentcore-deploy] $*"; }
err()  { echo "[agentcore-deploy] ERROR: $*" >&2; }
die()  { err "$@"; exit 1; }

# ── Validate environment ────────────────────────────────────────────────

if [[ ! " ${VALID_ENVS[*]} " =~ " ${ENV} " ]]; then
  die "Invalid environment '${ENV}'. Must be one of: ${VALID_ENVS[*]}"
fi

ENV_CONFIG="${PROJECT_ROOT}/config/environments/${ENV}.yaml"
[[ -f "$ENV_CONFIG" ]] || die "Environment config not found: ${ENV_CONFIG}"

log "Deploying to AgentCore — environment: ${ENV}"

# ── Pre-flight checks ──────────────────────────────────────────────────

# AWS CLI
if ! command -v aws &>/dev/null; then
  die "AWS CLI not found. Install: https://docs.aws.amazon.com/cli/latest/userguide/install-cliv2.html"
fi

if ! aws sts get-caller-identity &>/dev/null; then
  die "AWS credentials not configured. Run 'aws configure' or set AWS_PROFILE."
fi

# AgentCore CLI (0.3.0+ uses 'agentcore' command)
if ! command -v agentcore &>/dev/null; then
  die "AgentCore CLI not found. Install: pip install bedrock-agentcore-starter-toolkit"
fi

# Entrypoint file
ENTRYPOINT="${PROJECT_ROOT}/agent_entrypoint.py"
[[ -f "$ENTRYPOINT" ]] || die "Entrypoint not found: ${ENTRYPOINT}"

# requirements.txt
REQUIREMENTS="${PROJECT_ROOT}/requirements.txt"
[[ -f "$REQUIREMENTS" ]] || die "requirements.txt not found: ${REQUIREMENTS}"

AWS_ACCOUNT="${AWS_ACCOUNT_OVERRIDE:-$(aws sts get-caller-identity --query Account --output text)}"
log "AWS Account: ${AWS_ACCOUNT}"

# ── Load environment config ─────────────────────────────────────────────

PYTHON="${PROJECT_ROOT}/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python3"

read_config() {
  "$PYTHON" -c "
import yaml, sys
with open('${ENV_CONFIG}') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('$1', '$2'))
"
}

TABLE_NAME=$(read_config "dynamodb_table" "GpuProvisioningInstances-${ENV}")
SSM_PARAM=$(read_config "ssm_parameter" "/gpu-scheduler/${ENV}/regions")
BEDROCK_MODEL=$(read_config "bedrock_model_id" "us.anthropic.claude-sonnet-4-20250514-v1:0")
BEDROCK_REGION="${AWS_REGION_OVERRIDE:-$(read_config "bedrock_region" "us-west-2")}"

log "Config — Table: ${TABLE_NAME} | SSM: ${SSM_PARAM} | Model: ${BEDROCK_MODEL} | Region: ${BEDROCK_REGION}"

# ── Step 1: Verify AgentCore config ─────────────────────────────────────

AGENTCORE_CONFIG="${PROJECT_ROOT}/.bedrock_agentcore.yaml"
if [[ ! -f "$AGENTCORE_CONFIG" ]]; then
  die ".bedrock_agentcore.yaml not found. Run 'agentcore configure' interactively first."
fi
log "AgentCore config found: ${AGENTCORE_CONFIG}"

# ── Step 1b: Destroy existing agent if artifact type mismatch ───────────
# AgentCore does not allow changing artifact type (container ↔ direct_code_deploy)
# on an existing agent. Only destroy if the existing agent was deployed with
# a different deployment_type (e.g. container). If already direct_code_deploy,
# agentcore deploy --auto-update-on-conflict handles updates in-place.

EXISTING_AGENT_ID=$("$PYTHON" -c "
import yaml
with open('${AGENTCORE_CONFIG}') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('agents', {}).get('agent_entrypoint', {}).get('bedrock_agentcore', {}).get('agent_id', '') or '')
" 2>/dev/null || echo "")

CURRENT_DEPLOY_TYPE=$("$PYTHON" -c "
import yaml
with open('${AGENTCORE_CONFIG}') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('agents', {}).get('agent_entrypoint', {}).get('deployment_type', 'container'))
" 2>/dev/null || echo "container")

if [[ -n "$EXISTING_AGENT_ID" && "$CURRENT_DEPLOY_TYPE" != "direct_code_deploy" ]]; then
  log "Existing agent detected: ${EXISTING_AGENT_ID}"
  log "Destroying old agent to switch to direct_code_deploy mode..."
  # Back up the config before destroy (destroy deletes the yaml file)
  cp "${AGENTCORE_CONFIG}" "${AGENTCORE_CONFIG}.bak"
  agentcore destroy --agent agent_entrypoint --force 2>&1 || {
    log "WARN: destroy returned non-zero (agent may already be deleted), continuing..."
  }
  # Restore config and clear stale agent_id/agent_arn so deploy creates fresh
  if [[ ! -f "${AGENTCORE_CONFIG}" ]]; then
    cp "${AGENTCORE_CONFIG}.bak" "${AGENTCORE_CONFIG}"
  fi
  "$PYTHON" -c "
import yaml
with open('${AGENTCORE_CONFIG}') as f:
    cfg = yaml.safe_load(f)
ac = cfg.get('agents', {}).get('agent_entrypoint', {}).get('bedrock_agentcore', {})
ac['agent_id'] = None
ac['agent_arn'] = None
ac['agent_session_id'] = None
# Also clear execution role since destroy deleted it — deploy will recreate
aws_cfg = cfg.get('agents', {}).get('agent_entrypoint', {}).get('aws', {})
aws_cfg['execution_role'] = None
aws_cfg['execution_role_auto_create'] = True
with open('${AGENTCORE_CONFIG}', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
print('Config restored with cleared agent_id and execution_role')
"
  rm -f "${AGENTCORE_CONFIG}.bak"
  log "Old container agent destroyed. Config restored. Deploy will create a new agent and role."
else
  if [[ -n "$EXISTING_AGENT_ID" ]]; then
    log "Agent already using direct_code_deploy, will update in-place."
  else
    log "No existing agent found, will create new one."
  fi
fi

MEMORY_ID=$(read_config "memory_id" "gpu_scheduler_memory-1az3i38LW2")
MEMORY_REGION=$(read_config "memory_region" "us-west-2")

# ── Step 2: Clear cached deployment artifacts ───────────────────────────

CACHE_DIR="${PROJECT_ROOT}/.bedrock_agentcore/agent_entrypoint"
if [[ -d "$CACHE_DIR" ]]; then
  log "Clearing cached dependency artifacts..."
  rm -f "$CACHE_DIR/dependencies.zip" "$CACHE_DIR/dependencies.hash"
  log "Dependency cache cleared: ${CACHE_DIR}"
fi

# ── Step 3: Temporarily exclude large directories from packaging ─────────
# AgentCore CLI packages all files in source_path. The 01-network/ directory
# (Terraform providers, ~683MB) causes the artifact to exceed the 750MB limit.
# We temporarily move it out before deploy and restore it after.

TEMP_EXCLUDE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/agentcore-exclude.XXXXXX")
DIRS_TO_EXCLUDE=("01-network" ".hypothesis" ".pytest_cache")
MOVED_DIRS=()

# Ensure directories are restored even if the script fails
restore_dirs() {
  for dir_name in "${MOVED_DIRS[@]}"; do
    if [[ -d "${TEMP_EXCLUDE_DIR}/${dir_name}" ]]; then
      mv "${TEMP_EXCLUDE_DIR}/${dir_name}" "${PROJECT_ROOT}/${dir_name}"
    fi
  done
  rm -rf "$TEMP_EXCLUDE_DIR" 2>/dev/null || true
}
trap restore_dirs EXIT

for dir_name in "${DIRS_TO_EXCLUDE[@]}"; do
  if [[ -d "${PROJECT_ROOT}/${dir_name}" ]]; then
    mv "${PROJECT_ROOT}/${dir_name}" "${TEMP_EXCLUDE_DIR}/${dir_name}"
    MOVED_DIRS+=("$dir_name")
    log "Temporarily moved ${dir_name}/ out of source tree"
  fi
done

# ── Step 4: Deploy to AgentCore ─────────────────────────────────────────

log "Deploying agent to AgentCore Runtime (direct_code_deploy mode)..."
log "Memory — ID: ${MEMORY_ID} | Region: ${MEMORY_REGION}"

# Load AUTH_SECRET_KEY from SSM Parameter Store
AUTH_SSM_PARAM="/gpu-scheduler/${ENV}/auth-secret-key"
log "Loading AUTH_SECRET_KEY from SSM: ${AUTH_SSM_PARAM}"
AUTH_SECRET_KEY=$(aws ssm get-parameter \
  --name "${AUTH_SSM_PARAM}" \
  --with-decryption \
  --query "Parameter.Value" \
  --output text 2>/dev/null) \
  || die "Failed to load AUTH_SECRET_KEY from SSM parameter: ${AUTH_SSM_PARAM}. Create it with: aws ssm put-parameter --name '${AUTH_SSM_PARAM}' --type SecureString --value '<your-secret>'"

agentcore deploy \
  --auto-update-on-conflict \
  --env SCHEDULER_ENV="${ENV}" \
  --env SSM_PARAMETER="${SSM_PARAM}" \
  --env DYNAMODB_TABLE="${TABLE_NAME}" \
  --env BEDROCK_MODEL_ID="${BEDROCK_MODEL}" \
  --env BEDROCK_REGION="${BEDROCK_REGION}" \
  --env MEMORY_ID="${MEMORY_ID}" \
  --env MEMORY_REGION="${MEMORY_REGION}" \
  --env AUTH_SECRET_KEY="${AUTH_SECRET_KEY}"
DEPLOY_EXIT=$?

# ── Step 5: Restore excluded directories ────────────────────────────────

for dir_name in "${MOVED_DIRS[@]}"; do
  if [[ -d "${TEMP_EXCLUDE_DIR}/${dir_name}" ]]; then
    mv "${TEMP_EXCLUDE_DIR}/${dir_name}" "${PROJECT_ROOT}/${dir_name}"
    log "Restored ${dir_name}/"
  fi
done
rm -rf "$TEMP_EXCLUDE_DIR"

if [[ $DEPLOY_EXIT -ne 0 ]]; then
  die "agentcore deploy failed (exit code: $DEPLOY_EXIT)"
fi

# ── Step 6: Attach IAM policies to execution role ───────────────────────
# Done AFTER deploy because destroy may have deleted the role and deploy
# recreates it. We re-read the config to get the (possibly new) role ARN.

EXECUTION_ROLE_ARN=$("$PYTHON" -c "
import yaml
with open('${AGENTCORE_CONFIG}') as f:
    cfg = yaml.safe_load(f)
agent_cfg = cfg.get('agents', {}).get('agent_entrypoint', {}).get('aws', {})
print(agent_cfg.get('execution_role', ''))
" 2>/dev/null || echo "")

if [[ -n "$EXECUTION_ROLE_ARN" ]]; then
  ROLE_NAME=$(echo "$EXECUTION_ROLE_ARN" | sed 's|.*/||')
  log "Attaching IAM policies to role: ${ROLE_NAME}"

  # --- 4a: AgentCore Memory permissions ---
  MEMORY_ARN="arn:aws:bedrock-agentcore:${BEDROCK_REGION}:${AWS_ACCOUNT}:memory/${MEMORY_ID}"

  MEMORY_POLICY=$(cat <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "BedrockAgentCoreMemoryAccess",
      "Effect": "Allow",
      "Action": [
        "bedrock-agentcore:CreateMemoryRecord",
        "bedrock-agentcore:RetrieveMemoryRecords",
        "bedrock-agentcore:DeleteMemoryRecord",
        "bedrock-agentcore:UpdateMemoryRecord",
        "bedrock-agentcore:CreateEvent",
        "bedrock-agentcore:ListEvents",
        "bedrock-agentcore:RetrieveMemories",
        "bedrock-agentcore:GetMemory",
        "bedrock-agentcore:ListMemories"
      ],
      "Resource": [
        "${MEMORY_ARN}",
        "${MEMORY_ARN}/*"
      ]
    }
  ]
}
EOF
)

  aws iam put-role-policy \
    --role-name "${ROLE_NAME}" \
    --policy-name "BedrockAgentCoreMemoryAccess" \
    --policy-document "${MEMORY_POLICY}" \
    2>/dev/null \
    && log "Memory IAM policy attached" \
    || log "WARN: Could not attach Memory policy"

  # --- 4b: S3 permissions for direct_code_deploy ---
  S3_POLICY=$(cat <<S3EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "S3DirectCodeDeploy",
      "Effect": "Allow",
      "Action": [
        "s3:PutObject",
        "s3:GetObject",
        "s3:ListBucket",
        "s3:CreateBucket",
        "s3:GetBucketLocation"
      ],
      "Resource": [
        "arn:aws:s3:::bedrock-agentcore-*",
        "arn:aws:s3:::bedrock-agentcore-*/*"
      ]
    }
  ]
}
S3EOF
)

  aws iam put-role-policy \
    --role-name "${ROLE_NAME}" \
    --policy-name "S3DirectCodeDeployAccess" \
    --policy-document "${S3_POLICY}" \
    2>/dev/null \
    && log "S3 direct_code_deploy policy attached" \
    || log "WARN: Could not attach S3 policy"

  # --- 4c: Business permissions (DynamoDB, EC2, SSM, Bedrock) ---
  BUSINESS_POLICY=$(cat <<BIZEOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "DynamoDB",
      "Effect": "Allow",
      "Action": [
        "dynamodb:PutItem",
        "dynamodb:GetItem",
        "dynamodb:BatchWriteItem",
        "dynamodb:BatchGetItem",
        "dynamodb:Query",
        "dynamodb:Scan",
        "dynamodb:UpdateItem",
        "dynamodb:DeleteItem",
        "dynamodb:DescribeTable"
      ],
      "Resource": [
        "arn:aws:dynamodb:*:${AWS_ACCOUNT}:table/GpuProvisioningInstances-*",
        "arn:aws:dynamodb:*:${AWS_ACCOUNT}:table/GpuProvisioningInstances-*/index/*"
      ]
    },
    {
      "Sid": "EC2",
      "Effect": "Allow",
      "Action": [
        "ec2:RunInstances",
        "ec2:TerminateInstances",
        "ec2:DescribeInstances",
        "ec2:DescribeInstanceTypeOfferings",
        "ec2:DescribeSubnets",
        "ec2:DescribeSecurityGroups",
        "ec2:DescribeAvailabilityZones",
        "ec2:DescribeImages",
        "ec2:CreateTags"
      ],
      "Resource": "*"
    },
    {
      "Sid": "SSMRead",
      "Effect": "Allow",
      "Action": [
        "ssm:GetParameter",
        "ssm:GetParameters",
        "ssm:GetParametersByPath"
      ],
      "Resource": "arn:aws:ssm:*:${AWS_ACCOUNT}:parameter/gpu-scheduler/*"
    },
    {
      "Sid": "Bedrock",
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": "*"
    }
  ]
}
BIZEOF
)

  aws iam put-role-policy \
    --role-name "${ROLE_NAME}" \
    --policy-name "GpuSchedulerBusinessAccess" \
    --policy-document "${BUSINESS_POLICY}" \
    2>/dev/null \
    && log "Business policy (DynamoDB/EC2/SSM/Bedrock) attached" \
    || log "WARN: Could not attach business policy"
else
  log "WARN: Could not determine execution role, skipping IAM policies"
fi

log "AgentCore deployment complete for environment: ${ENV}"
log ""
log "Verify with:"
log "  agentcore status"
