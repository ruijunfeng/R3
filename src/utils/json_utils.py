import json

def load_json(file_path: str) -> dict:
    with open(file_path, "r") as file:
        data = json.load(file)
    return data

def save_json(file_path: str, data: list):
    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)

def update_json(file_path: str, key, value):
    # Read the data from the existing json file
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    
    # Add new key-value pair
    data[key] = value
    
    # Write back into json file
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def load_jsonl(file_path: str) -> list:
    data = []
    try:
        with open(file_path, "r") as file:
            for line in file:
                data.append(json.loads(line.strip()))
    except (json.JSONDecodeError, OSError) as e:
        print(f"Error reading {file_path}: {e}")
    return data

def save_jsonl(file_path: str, data: list):
    with open(file_path, "w") as file:
        for line in data:
            file.write(json.dumps(line) + "\n")

def update_jsonl(file_path: str, data: dict):
    with open(file_path, "a") as file:
        json.dump(data, file)
        file.write("\n")
