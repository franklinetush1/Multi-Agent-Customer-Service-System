import boto3
import config

print(f"Connecting to {config.AGENTCORE_RUNTIME_ARN}...")
client = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)

try:
    response = client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        runtimeSessionId='12345678-1234-1234-1234-123456789012',  # Length: 36 chars
        payload=b'Hello'
    )
    print("API Call Succeeded!")
    print(response)
except Exception as e:
    print("API Call returned an error (expected because the stub is empty).")
    print(f"Error details: {e}")