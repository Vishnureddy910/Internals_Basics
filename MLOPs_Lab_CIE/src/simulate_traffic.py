import requests
import random
import time

URL = "http://127.0.0.1:9000/infer"

def send_request(data):
    response = requests.post(URL, json=data)
    print(response.json())

# 40 normal requests
for _ in range(40):
    data = {
        "population_density": random.randint(100, 10000),
        "vaccination_pct": random.uniform(30, 95),
        "sanitation_index": random.uniform(1, 10),
        "rainfall_mm": random.uniform(50, 500)
    }
    send_request(data)
    time.sleep(0.1)

# 10 drifted requests
for _ in range(10):
    data = {
        "population_density": random.randint(15000, 25000),
        "vaccination_pct": random.uniform(120, 200),
        "sanitation_index": random.uniform(1, 10),
        "rainfall_mm": random.uniform(50, 500)
    }
    send_request(data)
    time.sleep(0.1)
