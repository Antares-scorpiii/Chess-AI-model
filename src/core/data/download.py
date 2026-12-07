import requests
import os
import argparse

def download_lichess_games(username: str, output_path: str, max_games: int = 20000):
    """
    Download all games for a user via Lichess API.
    Returns PGN file saved to output_path.
    """
    url = f"https://lichess.org/api/games/user/{username}"
    params = {
        "max": max_games,
        #"rated": "true",
        "perfType": "rapid,blitz",
        "clocks": "true",        
        "evals": "false",
        "opening": "true",
    }
    headers = {"Accept": "application/x-chess-pgn"}
    
    print(f"Downloading games for {username}...")
    response = requests.get(url, params=params, headers=headers, stream=True)
    response.raise_for_status()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    print(f"Downloaded games to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    download_lichess_games(args.username, args.output)
