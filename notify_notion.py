"""
Notion DB update script for experiment tracking.

Usage:
    python notify_notion.py --name efficientnet_ch26 --status done --accuracy 0.87
    python notify_notion.py --name resnet50_ch31 --status failed
"""
import argparse
import os
import requests


NOTION_API = "https://api.notion.com/v1"
DATABASE_ID = os.environ.get("NOTION_DB_ID", "30dd33500b3d80248854fb59d5d2e335")


def get_token():
    secret_file = os.path.expanduser("~/.notion_secret")
    if os.path.exists(secret_file):
        with open(secret_file) as f:
            for line in f:
                if line.startswith("NOTION_TOKEN="):
                    return line.strip().split("=", 1)[1]
    return os.environ.get("NOTION_TOKEN")


def find_page_by_name(token, name):
    """Search for a page ID by experiment name in the database."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json",
    }
    resp = requests.post(
        f"{NOTION_API}/databases/{DATABASE_ID}/query",
        headers=headers,
        json={"filter": {"property": "Name", "title": {"equals": name}}},
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    if not results:
        print(f"[!] Entry '{name}' not found in the database.")
        return None
    return results[0]["id"]


def update_page(token, page_id, status, accuracy=None):
    """Update Status and Accuracy fields of a Notion page."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json",
    }
    props = {
        "Status": {"select": {"name": status}},
    }
    if accuracy is not None:
        props["Accuracy"] = {"number": float(accuracy)}

    resp = requests.patch(
        f"{NOTION_API}/pages/{page_id}",
        headers=headers,
        json={"properties": props},
    )
    resp.raise_for_status()
    print(f"[OK] Notion updated: {status}" + (f", accuracy={accuracy}" if accuracy else ""))


def parse_accuracy_from_results(results_txt):
    """Parse N-Caltech face detection ratio from detection_results.txt.
    Falls back to Total line if no ncaltech line is found.
    """
    try:
        with open(results_txt) as f:
            lines = f.readlines()

        ncaltech_line = None
        total_line = None
        for line in lines:
            s = line.strip()
            if "ncaltech" in s.lower():
                ncaltech_line = s
            if s.startswith("Total:"):
                total_line = s

        target = ncaltech_line or total_line
        if target:
            # "images_ncaltech_Final: 3458 images -> 3288 faces"
            # or "Total: 10295 images -> 9354 faces"
            parts = target.replace(":", " ").split()
            # find 'images' and '->' pattern
            for i, p in enumerate(parts):
                if p == "images" and i > 0:
                    images = int(parts[i - 1])
                    faces = int(parts[i + 2])  # skip '->'
                    if images > 0:
                        label = "ncaltech" if ncaltech_line else "total"
                        print(f"[*] Accuracy source: {label} ({faces}/{images})")
                        return round(faces / images, 4)
    except Exception as e:
        print(f"[!] Failed to parse accuracy: {e}")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Experiment name (Notion Name column)")
    parser.add_argument("--status", required=True, choices=["pending", "running", "done", "failed"])
    parser.add_argument("--accuracy", type=float, default=None, help="Accuracy value (optional)")
    parser.add_argument("--results_txt", type=str, default=None,
                        help="Path to detection_results.txt for automatic accuracy parsing")
    args = parser.parse_args()

    token = get_token()
    if not token:
        print("[ERROR] NOTION_TOKEN not found. Check ~/.notion_secret")
        return

    # Auto-parse accuracy from results file if provided
    accuracy = args.accuracy
    if accuracy is None and args.results_txt:
        accuracy = parse_accuracy_from_results(args.results_txt)

    page_id = find_page_by_name(token, args.name)
    if page_id:
        update_page(token, page_id, args.status, accuracy)


if __name__ == "__main__":
    main()
