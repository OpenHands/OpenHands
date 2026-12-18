import json
import os
import urllib.request

values = [
    {"key": "merged_prs", "type": "number", "value": 7},
    {"key": "reviewed_prs", "type": "number", "value": 12},
]
body = json.dumps({"values": values}).encode()
url = os.environ["AUTOMATION_OUTCOME_URL"]
token = os.environ["AUTOMATION_FACTORY_TOKEN"]
request = urllib.request.Request(
    url,
    data=body,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
)
with urllib.request.urlopen(request, timeout=30) as response:
    print(response.status, response.read().decode())
