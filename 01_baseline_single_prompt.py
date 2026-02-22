"""
Baseline: generate a job description with a single LLM call.
No agents, no structured output — just one prompt to Nova Pro.
"""

import time
import json
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
MODEL_ID = "amazon.nova-pro-v1:0"

role_title = "Senior ML Engineer"

prompt = f"""Create a complete job description for a {role_title} position.
Include: role summary, responsibilities, required qualifications,
preferred qualifications, salary range, and benefits."""

start = time.time()

resp = bedrock.converse(
    modelId=MODEL_ID,
    messages=[{"role": "user", "content": [{"text": prompt}]}],
    inferenceConfig={"maxTokens": 2048, "temperature": 0.7}
)

elapsed = time.time() - start

output_text = resp["output"]["message"]["content"][0]["text"]
usage = resp["usage"]
input_tokens = usage["inputTokens"]
output_tokens = usage["outputTokens"]

# Nova Pro pricing: $0.0008/1K input, $0.0032/1K output
cost = (input_tokens / 1000 * 0.0008) + (output_tokens / 1000 * 0.0032)

print("=" * 60)
print(f"BASELINE — Single Prompt JD: {role_title}")
print("=" * 60)
print(output_text)
print("\n" + "-" * 60)
print(f"Latency:       {elapsed:.1f}s")
print(f"Input tokens:  {input_tokens}")
print(f"Output tokens: {output_tokens}")
print(f"Est. cost:     ${cost:.4f}")
